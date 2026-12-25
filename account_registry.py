from __future__ import annotations

import argparse
import asyncio
import random
import sys
from typing import Any

import ai_engine
import browser_inspector
import db
import public_harvester
import reply_verifier
import scout_agents
import sync_bookmarks
from config import settings

SKIP_HANDLES = {"unknown", "hackernews", "github", "devto", "lowendbox", "vijay_upload"}
TARGET_REGISTRY_SIZE = 1000


def _compute_tier(signal_score: float, bait_posts: int, working_posts: int) -> str:
    if bait_posts >= 2 and working_posts == 0:
        return "MUTED"
    if signal_score >= 8.2:
        return "S"
    if signal_score >= 6.8:
        return "A"
    return "B"


def bootstrap_from_db() -> dict[str, Any]:
    """
    Immediately seed `tracked_accounts` from all unique real X authors already in Neon
    (bookmarks + scouts), scoring each by freebie yield, live-verified rate, and reply verdict.
    """
    with db.get_conn() as conn:
        rows = conn.execute(
            """
            SELECT lower(trim(author_handle)) AS handle,
                   MAX(author_name) AS display_name,
                   COUNT(*) AS total_posts,
                   COUNT(*) FILTER (WHERE is_freebie) AS freebie_posts,
                   COUNT(*) FILTER (WHERE reply_verdict = 'working' OR live_status = 'active') AS working_posts,
                   COUNT(*) FILTER (WHERE reply_verdict = 'bait') AS bait_posts,
                   AVG(GREATEST(worthwhile_score, personal_score)) AS avg_score
            FROM bookmarks
            WHERE author_handle IS NOT NULL
              AND lower(trim(author_handle)) <> ''
              AND author_handle NOT LIKE 'r/%%'
            GROUP BY lower(trim(author_handle))
            """
        ).fetchall()

        upserted = 0
        for r in rows:
            h = (r["handle"] or "").lstrip("@")
            if not h or h in SKIP_HANDLES or "." in h:
                continue
            total = int(r["total_posts"] or 0)
            freebies = int(r["freebie_posts"] or 0)
            working = int(r["working_posts"] or 0)
            bait = int(r["bait_posts"] or 0)
            avg_s = float(r["avg_score"] or 6.5)

            # Signal formula: rewards consistent freebie/working posters, penalizes bait
            freebie_ratio = freebies / max(1, total)
            sig = round(
                max(
                    1.0,
                    min(
                        10.0,
                        (avg_s * 0.65)
                        + (freebie_ratio * 2.2)
                        + min(1.5, working * 0.5)
                        + min(0.8, total * 0.15)
                        - (bait * 2.0),
                    ),
                ),
                2,
            )
            tier = _compute_tier(sig, bait, working)
            conn.execute(
                """
                INSERT INTO tracked_accounts (
                    handle, display_name, tier, signal_score, total_posts,
                    freebie_posts, working_posts, bait_posts, discovered_from
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'db_bootstrap')
                ON CONFLICT (handle) DO UPDATE SET
                    display_name = COALESCE(EXCLUDED.display_name, tracked_accounts.display_name),
                    total_posts = GREATEST(tracked_accounts.total_posts, EXCLUDED.total_posts),
                    freebie_posts = GREATEST(tracked_accounts.freebie_posts, EXCLUDED.freebie_posts),
                    working_posts = GREATEST(tracked_accounts.working_posts, EXCLUDED.working_posts),
                    bait_posts = GREATEST(tracked_accounts.bait_posts, EXCLUDED.bait_posts),
                    signal_score = EXCLUDED.signal_score,
                    tier = EXCLUDED.tier;
                """,
                (h, r.get("display_name") or h, tier, sig, total, freebies, working, bait),
            )
            upserted += 1
        conn.commit()
    return {"bootstrapped": upserted, **get_registry_stats()}


def register_discovered_author(
    handle: str,
    display_name: str | None = None,
    *,
    is_freebie: bool = True,
    score: float = 7.5,
    discovered_from: str = "scout",
) -> None:
    """Snowball new high-signal authors into `tracked_accounts` toward 1,000 ranked accounts."""
    h = (handle or "").strip().lstrip("@").lower()
    if not h or h in SKIP_HANDLES or h.startswith("r/") or "." in h:
        return
    tier = _compute_tier(score, 0, 1 if is_freebie else 0)
    with db.get_conn() as conn:
        conn.execute(
            """
            INSERT INTO tracked_accounts (
                handle, display_name, tier, signal_score, total_posts, freebie_posts, discovered_from
            ) VALUES (%s, %s, %s, %s, 1, %s, %s)
            ON CONFLICT (handle) DO UPDATE SET
                total_posts = tracked_accounts.total_posts + 1,
                freebie_posts = tracked_accounts.freebie_posts + EXCLUDED.freebie_posts,
                signal_score = LEAST(10.0, (tracked_accounts.signal_score * 0.7) + (EXCLUDED.signal_score * 0.3)),
                tier = CASE
                    WHEN tracked_accounts.tier = 'MUTED' THEN 'MUTED'
                    WHEN ((tracked_accounts.signal_score * 0.7) + (EXCLUDED.signal_score * 0.3)) >= 8.2 THEN 'S'
                    WHEN ((tracked_accounts.signal_score * 0.7) + (EXCLUDED.signal_score * 0.3)) >= 6.8 THEN 'A'
                    ELSE 'B'
                END;
            """,
            (h, display_name or h, tier, round(score, 2), 1 if is_freebie else 0, discovered_from),
        )
        conn.commit()


def get_registry_stats() -> dict[str, Any]:
    with db.get_conn() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COUNT(*) FILTER (WHERE tier = 'S') AS s_tier,
                COUNT(*) FILTER (WHERE tier = 'A') AS a_tier,
                COUNT(*) FILTER (WHERE tier = 'B') AS b_tier,
                COUNT(*) FILTER (WHERE tier = 'MUTED') AS muted
            FROM tracked_accounts
            """
        ).fetchone()
        top_s = conn.execute(
            """
            SELECT handle, tier, round(signal_score::numeric, 1) AS score, freebie_posts, working_posts
            FROM tracked_accounts
            WHERE tier IN ('S', 'A')
            ORDER BY CASE tier WHEN 'S' THEN 1 ELSE 2 END, signal_score DESC, freebie_posts DESC
            LIMIT 10
            """
        ).fetchall()
    out = {k: int(v or 0) for k, v in (row or {}).items()}
    out["target"] = TARGET_REGISTRY_SIZE
    out["top_accounts"] = [dict(x) for x in top_s]
    return out


async def poll_top_accounts(batch_size: int = 8) -> dict[str, int]:
    """
    100% read-only polite monitoring of the highest-priority S-Tier & A-Tier tracked accounts
    (never follows, never likes, never writes). Checks newest tweets + replies, verifies
    working vs. bait, and saves worthwhile drops straight to Neon for Calm Windows / Flash Alerts.
    """
    cookie_file = scout_agents._load_scout_x_cookies()
    if not cookie_file:
        return {"polled": 0, "new_items": 0, "flash_ready": 0}

    with db.get_conn() as conn:
        due = conn.execute(
            """
            SELECT handle, last_tweet_id, tier
            FROM tracked_accounts
            WHERE tier IN ('S', 'A')
            ORDER BY CASE tier WHEN 'S' THEN 1 ELSE 2 END, last_checked_at ASC NULLS FIRST, signal_score DESC
            LIMIT %s
            """,
            (batch_size,),
        ).fetchall()

    if not due:
        return {"polled": 0, "new_items": 0, "flash_ready": 0}

    from twikit import Client

    client = Client("en-US")
    client.load_cookies(str(cookie_file))

    polled = 0
    new_items = 0
    flash_ready = 0

    for acc in due:
        handle = acc["handle"]
        try:
            await asyncio.sleep(random.uniform(4.5, 7.5))
            user = await client.get_user_by_screen_name(handle)
            tweets = await user.get_tweets("Tweets", count=4)
            polled += 1

            raw_list = [sync_bookmarks._extract_tweet_dict(t) for t in (tweets or []) if getattr(t, "id", None)]
            newest_id = raw_list[0]["tweet_id"] if raw_list else acc["last_tweet_id"]

            with db.get_conn() as conn:
                conn.execute(
                    "UPDATE tracked_accounts SET last_checked_at = NOW(), last_tweet_id = COALESCE(%s, last_tweet_id) WHERE handle = %s",
                    (newest_id, handle),
                )
                conn.commit()

            if not raw_list:
                continue

            existing = db.get_existing_tweet_ids([t["tweet_id"] for t in raw_list])
            from datetime import datetime, timezone
            now_utc = datetime.now(timezone.utc)
            fresh = []
            for t in raw_list:
                if t["tweet_id"] in existing or public_harvester.is_spam(t["text"]):
                    continue
                if reply_verifier.is_excluded_paid_subscription(t["text"]) or reply_verifier.is_irrelevant_consumer_noise(t["text"]):
                    continue
                ts = t.get("created_at")
                if isinstance(ts, datetime):
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=timezone.utc)
                    if (now_utc - ts).total_seconds() > 48 * 3600:
                        continue
                fresh.append(t)
            if not fresh:
                continue

            # Fetch top replies for fresh candidate posts to verify working vs. bait
            for t in fresh[:3]:
                t["top_comments"] = await sync_bookmarks._fetch_top_comments(client, t["tweet_id"], handle, limit=4)
                await asyncio.sleep(0.5)

            analyses = ai_engine.analyze_bookmarks_batch(fresh)
            verdicts = reply_verifier.verify_items_batch(fresh)

            for t in fresh:
                tid = t["tweet_id"]
                a = analyses[tid]
                v = verdicts[tid]
                if not a["is_freebie"] or v["reply_verdict"] in ("bait", "patched"):
                    continue
                ext = browser_inspector.pick_offer_url(t.get("urls") or [])
                rec = {
                    **t,
                    **a,
                    "source": "radar_account",
                    "worthwhile_score": 8 if acc["tier"] == "S" else 7,
                    "personal_score": 8.8 if acc["tier"] == "S" else 7.8,
                    "canonical_url": public_harvester.canonicalize_url(ext) if ext else None,
                    "notified": False,
                }
                db.upsert_bookmark(rec)
                reply_verifier.persist_verdicts([t], {tid: v})
                new_items += 1
                if v["reply_verdict"] == "working" and v["urgency_score"] >= 9:
                    flash_ready += 1

        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("429", "403", "401", "rate limit", "locked", "challenge")):
                print(f"[radar] X circuit breaker TRIPPED on @{handle}: {exc}", file=sys.stderr)
                break
            if any(k in msg for k in ("does not exist", "suspended", "not found")):
                with db.get_conn() as conn:
                    conn.execute(
                        "UPDATE tracked_accounts SET tier = 'MUTED', last_checked_at = NOW() WHERE handle = %s",
                        (handle,),
                    )
                    conn.commit()
            print(f"[radar] skipped @{handle}: {exc}", file=sys.stderr)

    return {"polled": polled, "new_items": new_items, "flash_ready": flash_ready}


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only High-Signal X Account Registry & Radar")
    parser.add_argument("--bootstrap", action="store_true", help="Seed tracked_accounts from existing Neon DB")
    parser.add_argument("--poll", type=int, default=0, help="Read-only poll N top S/A-tier accounts")
    args = parser.parse_args()

    if args.bootstrap:
        res = bootstrap_from_db()
        print(f"[radar] bootstrapped={res['bootstrapped']} total={res['total']}/{res['target']} S={res['s_tier']} A={res['a_tier']} B={res['b_tier']} muted={res['muted']}")
    if args.poll > 0:
        res = asyncio.run(poll_top_accounts(batch_size=args.poll))
        print("[radar poll]", res)


if __name__ == "__main__":
    main()
