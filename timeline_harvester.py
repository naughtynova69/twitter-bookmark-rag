from __future__ import annotations

import argparse
import asyncio
import random
import re
import sys
from datetime import datetime, timedelta, timezone
from typing import Any

import account_registry
import ai_engine
import browser_inspector
import db
import public_harvester
import reply_verifier
import scout_agents
import sync_bookmarks
from config import settings

_DEADLINE_HINT_RE = re.compile(
    r"\b(deadline|expires?|ends?\s+(?:on|today|tomorrow|this\s+week)|valid\s+until|limited\s+time|hackathon|grant|apply\s+by|free\s+credits?|always\s+free|vps)\b",
    re.I,
)


def _ensure_seen_table() -> None:
    with db.get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS seen_timeline_ids (
                tweet_id TEXT PRIMARY KEY,
                feed TEXT NOT NULL DEFAULT 'for_you',
                seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            CREATE INDEX IF NOT EXISTS idx_seen_timeline_at ON seen_timeline_ids (seen_at);
            """
        )
        conn.commit()


def _get_seen_ids(tweet_ids: list[str]) -> set[str]:
    if not tweet_ids:
        return set()
    _ensure_seen_table()
    with db.get_conn() as conn:
        rows = conn.execute(
            """
            SELECT tweet_id FROM seen_timeline_ids WHERE tweet_id = ANY(%s)
            UNION
            SELECT tweet_id FROM bookmarks WHERE tweet_id = ANY(%s)
            """,
            (tweet_ids, tweet_ids),
        ).fetchall()
    return {str(r["tweet_id"]) for r in rows}


def _mark_seen_ids(items: list[tuple[str, str]]) -> None:
    if not items:
        return
    _ensure_seen_table()
    with db.get_conn() as conn:
        for tid, feed in items:
            conn.execute(
                """
                INSERT INTO seen_timeline_ids (tweet_id, feed, seen_at)
                VALUES (%s, %s, NOW())
                ON CONFLICT (tweet_id) DO NOTHING
                """,
                (tid, feed),
            )
        # Keep rolling-wheel cursor table lean (14-day window)
        conn.execute("DELETE FROM seen_timeline_ids WHERE seen_at < NOW() - INTERVAL '14 days'")
        conn.commit()


def _passes_fast_prefilter(d: dict[str, Any]) -> bool:
    """Zero-LLM multi-parameter gate: freshness (<=24h or <=7d deadline), SWE/AI/VPS/Grants relevance, anti-spam."""
    txt = (d.get("text") or "").strip()
    if len(txt) < 28:
        return False
    if public_harvester.is_spam(txt):
        return False
    if reply_verifier.is_excluded_paid_subscription(txt) or reply_verifier.is_irrelevant_consumer_noise(txt):
        return False

    now = datetime.now(timezone.utc)
    ts = d.get("created_at")
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        age_h = (now - ts).total_seconds() / 3600.0
        if age_h > 168.0:
            return False
        if age_h > 24.0 and not _DEADLINE_HINT_RE.search(txt):
            return False
    return True


async def _fetch_feed_batch(client: Any, feed: str, count: int = 35) -> list[dict[str, Any]]:
    """Read-only rolling-wheel fetch of 'for_you' or 'following' Home Timeline."""
    out: list[dict[str, Any]] = []
    try:
        if feed == "for_you":
            results = await client.get_timeline(count=count)
        else:
            results = await client.get_latest_timeline(count=count)
        for t in results or []:
            tid = str(getattr(t, "id", ""))
            if not tid:
                continue
            d = sync_bookmarks._extract_tweet_dict(t)
            ext = browser_inspector.pick_offer_url(d.get("urls") or [])
            d["canonical_url"] = public_harvester.canonicalize_url(ext) if ext else None
            d["likes"] = int(getattr(t, "favorite_count", 0) or 0)
            d["_feed"] = feed
            out.append(d)
    except Exception as exc:
        msg = str(exc).lower()
        if any(code in msg for code in ("429", "403", "401", "rate limit", "locked", "challenge", "suspended")):
            raise RuntimeError(f"X_CIRCUIT_TRIP:{exc}")
        print(f"[timeline] {feed} fetch warning: {repr(exc)}", file=sys.stderr)
    return out


async def run_timeline_harvest(count: int = 25, min_score: int = 8, verify_pages: bool = True) -> dict[str, int]:
    """
    Rolling-Wheel X Home Timeline ('For You' + 'Following') Harvester:
    1) Pulls latest batch from both feeds (read-only).
    2) Immediately stops / filters out any tweet_id already in `seen_timeline_ids` or `bookmarks`
       (eliminates rolling-wheel duplicates & re-scoring waste!).
    3) Applies zero-LLM freshness + SWE/AI/VPS/Grants pre-filter.
    4) Scores brand-new candidates in 1 batched Groq 20B call.
    5) Fetches top 4 replies for winners (>= min_score) and runs honest reply verification.
    6) Saves verified fresh winners to Neon with source='home_timeline' + 384-dim pgvector embedding.
    """
    cookie_file = sync_bookmarks._normalize_cookies_source()
    from twikit import Client

    client = Client("en-US", timeout=25)
    client.load_cookies(str(cookie_file))

    raw_items: list[dict[str, Any]] = []
    circuit_tripped = False
    for feed in ("for_you", "following"):
        try:
            batch = await _fetch_feed_batch(client, feed, count=count)
            raw_items.extend(batch)
            await asyncio.sleep(random.uniform(2.0, 3.8))
        except RuntimeError as exc:
            if "X_CIRCUIT_TRIP" in str(exc):
                circuit_tripped = True
                print(f"[timeline] Circuit breaker tripped (account protected): {exc}", file=sys.stderr)
                break

    if not raw_items:
        return {"pulled": 0, "unseen": 0, "prefiltered": 0, "kept": 0}

    # Deduplicate within current wheel pass
    by_id: dict[str, dict[str, Any]] = {}
    for it in raw_items:
        by_id.setdefault(it["tweet_id"], it)
    unique_items = list(by_id.values())

    # Rolling-wheel boundary: skip EVERYTHING already seen on prior 10-min cycles
    already_seen = _get_seen_ids([it["tweet_id"] for it in unique_items])
    unseen = [it for it in unique_items if it["tweet_id"] not in already_seen]

    # Mark ALL pulled IDs as seen immediately so rejected noise is never re-scored on next wheel pass
    _mark_seen_ids([(it["tweet_id"], it.get("_feed", "for_you")) for it in unseen])

    if not unseen:
        db.record_agent_run(
            "home_timeline",
            "X Home Timeline (For You + Following)",
            "⚡",
            status="ok",
            scanned=len(unique_items),
            kept=0,
            notified=0,
            schedule_label="Every 10m (Rolling-Wheel)",
        )
        return {"pulled": len(unique_items), "unseen": 0, "prefiltered": 0, "kept": 0}

    # Fast zero-LLM multi-parameter pre-filter + canonical URL dedup
    existing_urls = db.get_existing_canonical_urls([it.get("canonical_url") or "" for it in unseen])
    candidates: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for it in unseen:
        if not _passes_fast_prefilter(it):
            continue
        cu = it.get("canonical_url")
        if cu and (cu in existing_urls or cu in seen_urls):
            continue
        if cu:
            seen_urls.add(cu)
        candidates.append(it)

    if not candidates:
        db.record_agent_run(
            "home_timeline",
            "X Home Timeline (For You + Following)",
            "⚡",
            status="ok",
            scanned=len(unique_items),
            kept=0,
            notified=0,
            schedule_label="Every 10m (Rolling-Wheel)",
        )
        return {"pulled": len(unique_items), "unseen": len(unseen), "prefiltered": 0, "kept": 0}

    # Strict deal-only LLM scoring for Home Timeline (0 Requesty calls; rejects AI news/memes/chatter!)
    scored = ai_engine.score_scout_batch(candidates, agent_role="timeline_deals")
    winners = [
        t for t in candidates
        if scored[t["tweet_id"]].get("is_freebie") is True
        and scored[t["tweet_id"]].get("worthwhile_score", 0) >= min_score
    ]

    # Fetch top 4 replies + login-free thread unroll (via RustScrapling) for high-signal winners!
    import rscr_client

    if winners:
        for t in winners[:8]:
            if not circuit_tripped:
                try:
                    t["top_comments"] = await sync_bookmarks._fetch_top_comments(
                        client, t["tweet_id"], t.get("author_handle", ""), limit=4
                    )
                    await asyncio.sleep(0.4)
                except Exception:
                    t["top_comments"] = []
            # Unroll multi-tweet threads login-free (0 X cookies!) when thread markers appear
            txt_low = (t.get("text") or "").lower()
            if rscr_client.is_available() and any(m in txt_low for m in ("🧵", "1/", "thread", "👇")):
                unrolled = await rscr_client.unroll_x_thread(t.get("tweet_url") or "")
                if unrolled and len(unrolled) > len(t.get("text") or ""):
                    t["text"] = unrolled

    verdicts = reply_verifier.verify_items_batch(winners) if winners else {}
    kept_records: list[dict[str, Any]] = []

    for t in winners:
        s = scored[t["tweet_id"]]
        if not s.get("is_freebie"):
            continue
        blob = f"{s.get('offer_title','')} {s.get('offer_summary','')} {t.get('text','')}"
        if (
            reply_verifier.is_excluded_paid_subscription(blob)
            or reply_verifier.is_irrelevant_consumer_noise(blob)
            or reply_verifier.is_non_deal_chatter(blob)
        ):
            continue
        v = verdicts.get(t["tweet_id"]) or {"reply_verdict": "unconfirmed", "verdict_reason": None, "urgency_score": 6}
        if v["reply_verdict"] in ("bait", "patched"):
            account_registry.register_discovered_author(
                t.get("author_handle", ""), t.get("author_name"), is_freebie=False, score=2.0, discovered_from="home_timeline"
            )
            continue

        embed_input = f"{s['offer_title']}\n{s['offer_summary']}\n{t['text']}"
        embedding = ai_engine.embed_text(embed_input)
        rec = {
            **t,
            **s,
            "source": "home_timeline",
            "embedding": embedding,
            "notified": False,
        }
        db.upsert_bookmark(rec)
        reply_verifier.persist_verdicts([t], {t["tweet_id"]: v})
        account_registry.register_discovered_author(
            t.get("author_handle", ""),
            t.get("author_name"),
            is_freebie=bool(s.get("is_freebie")),
            score=float(s.get("worthwhile_score", 8.0)),
            discovered_from="home_timeline",
        )
        kept_records.append(rec)

    if verify_pages and kept_records and settings.VERIFY_OFFER_PAGES:
        sem = asyncio.Semaphore(4)

        async def _verify(rec: dict[str, Any]) -> None:
            async with sem:
                await browser_inspector.verify_bookmark_offer(rec)

        await asyncio.gather(*(_verify(r) for r in kept_records[:6]))

    db.record_agent_run(
        "home_timeline",
        "X Home Timeline (For You + Following)",
        "⚡",
        status="ok",
        scanned=len(unique_items),
        kept=len(kept_records),
        notified=0,
        schedule_label="Every 10m (Rolling-Wheel)",
    )
    return {
        "pulled": len(unique_items),
        "unseen": len(unseen),
        "prefiltered": len(candidates),
        "kept": len(kept_records),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rolling-Wheel X Home Timeline Harvester (For You + Following)")
    parser.add_argument("--count", type=int, default=25)
    parser.add_argument("--min-score", type=int, default=8)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()
    res = asyncio.run(run_timeline_harvest(count=args.count, min_score=args.min_score, verify_pages=not args.no_verify))
    print("[timeline_harvester]", res)


if __name__ == "__main__":
    main()
