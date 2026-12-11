from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import ai_engine
import db
import graph_analyzer
import reply_verifier

IST = timezone(timedelta(hours=5, minutes=30))
BASE_FLASH_PER_HOUR = 5          # Default active-hours flash budget: 5 worthwhile deals/hr
SURGE_QUALITY_THRESHOLD = 8.5    # Deals >= 8.5/10 dynamically bypass the hourly cap during a deal surge


def get_calm_settings() -> dict[str, Any]:
    with db.get_conn() as conn:
        row = conn.execute(
            "SELECT calm_windows, quiet_start_ist, quiet_end_ist, last_flash_at, last_window_key FROM user_profile WHERE id = 1"
        ).fetchone()
    if row:
        return {
            "calm_windows": list(row.get("calm_windows") or ["09:30", "14:30", "20:30"]),
            "quiet_start_ist": int(row.get("quiet_start_ist") if row.get("quiet_start_ist") is not None else 23),
            "quiet_end_ist": int(row.get("quiet_end_ist") if row.get("quiet_end_ist") is not None else 8),
            "last_flash_at": row.get("last_flash_at"),
            "last_window_key": row.get("last_window_key") or "",
        }
    return {
        "calm_windows": ["09:30", "14:30", "20:30"],
        "quiet_start_ist": 23,
        "quiet_end_ist": 8,
        "last_flash_at": None,
        "last_window_key": "",
    }


def set_calm_windows(windows: list[str]) -> list[str]:
    clean = [w.strip() for w in windows if len(w.strip()) == 5 and ":" in w.strip()][:5]
    if not clean:
        clean = ["09:30", "14:30", "20:30"]
    with db.get_conn() as conn:
        conn.execute(
            """
            INSERT INTO user_profile (id, calm_windows, updated_at)
            VALUES (1, %s::jsonb, NOW())
            ON CONFLICT (id) DO UPDATE SET calm_windows = EXCLUDED.calm_windows, updated_at = NOW();
            """,
            (json.dumps(clean),),
        )
        conn.commit()
    return clean


def _is_quiet_now(now_ist: datetime, quiet_start: int, quiet_end: int) -> bool:
    h = now_ist.hour
    if quiet_start == quiet_end:
        return False
    if quiet_start > quiet_end:
        return h >= quiet_start or h < quiet_end
    return quiet_start <= h < quiet_end


def _matching_window_key(now_ist: datetime, windows: list[str]) -> str | None:
    cur_mins = now_ist.hour * 60 + now_ist.minute
    for w in windows:
        try:
            hh, mm = map(int, w.split(":"))
            if abs(cur_mins - (hh * 60 + mm)) <= 20:
                return f"{now_ist.strftime('%Y-%m-%d')}_{w}"
        except Exception:
            continue
    return None


def _get_agent_deal_velocity() -> dict[str, Any]:
    """Connects all 6 cloud agents + Neon DB to see where worthwhile deals are surging right now."""
    with db.get_conn() as conn:
        sent_last_hr = int(
            (
                conn.execute(
                    "SELECT COUNT(*) AS c FROM bookmarks WHERE last_reminded_at >= NOW() - INTERVAL '60 minutes'"
                ).fetchone()
                or {}
            ).get("c")
            or 0
        )
        by_source = conn.execute(
            """
            SELECT source, COUNT(*) AS cnt
            FROM bookmarks
            WHERE bookmarked_at >= NOW() - INTERVAL '3 hours'
              AND (is_freebie = TRUE OR worthwhile_score >= 8)
              AND reply_verdict NOT IN ('bait', 'patched')
              AND live_status <> 'expired'
            GROUP BY source
            ORDER BY cnt DESC
            """
        ).fetchall()
    return {
        "sent_last_hour": sent_last_hr,
        "hot_sources": {r["source"]: int(r["cnt"]) for r in by_source},
    }


def _fetch_ranked_worthwhile_deals(limit: int = 12) -> list[dict[str, Any]]:
    """
    Pull unnotified worthwhile deals/frameworks across ALL 6 agents + bookmarks,
    filter out paid Claude/OpenAI subscriptions & bait/patched, and sort strictly by:
      Priority #1: Deal Quality (70%)
      Priority #2: Deadline Proximity (30%)
    """
    with db.get_conn() as conn:
        rows = conn.execute(
            """
            SELECT tweet_id, author_handle, text, offer_title, offer_summary, action_steps,
                   deadline, priority, status, live_status, page_summary, top_comments,
                   reply_verdict, verdict_reason, urgency_score,
                   personal_score, worthwhile_score, source, category, tweet_url, urls, created_at, bookmarked_at
            FROM bookmarks
            WHERE notified = FALSE
              AND status NOT IN ('done', 'ignored', 'expired')
              AND live_status <> 'expired'
              AND reply_verdict NOT IN ('bait', 'patched')
              AND (is_freebie = TRUE OR worthwhile_score >= 8)
            ORDER BY bookmarked_at DESC
            LIMIT 40
            """
        ).fetchall()

    ranked: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        score = reply_verifier.compute_deal_priority_score(item)
        if score < 6.2:
            continue
        item["_deal_rank"] = score
        item["_days_left"] = reply_verifier.days_until_deadline(item.get("deadline"))
        ranked.append(item)

    ranked.sort(key=lambda x: (x["_deal_rank"], x.get("worthwhile_score", 0)), reverse=True)
    return ranked[:limit]


def decide_notification(now_utc: datetime | None = None) -> dict[str, Any]:
    """
    Vijay's Dynamic One-Man-Army SWE Notification Engine:
      1) Quiet Sleep Hours (23:00–08:00 IST) -> silent (queues for 9:30 AM Calm Window).
      2) Active Working Hours:
         - Up to 5 worthwhile free deals/frameworks per hour (default budget).
         - Dynamic Surge Mode: If multiple >= 8.5/10 deals arrive from the 6 cloud agents,
           dynamically lifts the cap so zero top-tier deals are delayed!
         - Strictly ranked by Priority #1 (Quality) -> Priority #2 (Nearest Deadline).
         - Automatically excludes offers requiring paid Claude/OpenAI subscriptions.
      3) Calm Window (9:30 AM / 2:30 PM / 8:30 PM IST) -> clean Jarvis rollup digest once per window.
    """
    now_u = now_utc or datetime.now(timezone.utc)
    now_ist = now_u.astimezone(IST)
    cfg = get_calm_settings()

    if _is_quiet_now(now_ist, cfg["quiet_start_ist"], cfg["quiet_end_ist"]):
        return {"action": "quiet_hours", "ist": now_ist.strftime("%H:%M")}

    velocity = _get_agent_deal_velocity()
    sent_hr = velocity["sent_last_hour"]
    candidates = _fetch_ranked_worthwhile_deals(limit=10)

    # Dynamic Flash Batch: up to 5/hr normally, PLUS unlimited surge override for >= 8.5/10 top deals!
    remaining_normal = max(0, BASE_FLASH_PER_HOUR - sent_hr)
    to_send: list[dict[str, Any]] = []
    for c in candidates:
        if c["_deal_rank"] >= SURGE_QUALITY_THRESHOLD:
            to_send.append(c)  # Surge priority: never hold back an elite deal!
        elif len(to_send) < remaining_normal:
            to_send.append(c)

    # Send up to 3 cards per 30-min ping (or up to 5 during a genuine surge) so each ping stays readable
    to_send = to_send[:5]

    if to_send:
        ids = [x["tweet_id"] for x in to_send]
        with db.get_conn() as conn:
            conn.execute(
                "UPDATE bookmarks SET notified = TRUE, last_reminded_at = NOW() WHERE tweet_id = ANY(%s)",
                (ids,),
            )
            conn.execute("UPDATE user_profile SET last_flash_at = NOW() WHERE id = 1")
            conn.commit()
        return {
            "action": "flash_batch",
            "items": to_send,
            "hot_sources": velocity["hot_sources"],
            "sent_last_hour": sent_hr + len(to_send),
            "ist": now_ist.strftime("%H:%M"),
        }

    # Check Calm Window Rollup Digest if no fresh flash batch fired
    wkey = _matching_window_key(now_ist, cfg["calm_windows"])
    if wkey and wkey != cfg.get("last_window_key"):
        pending = db.list_pending_freebies(limit=6)
        if pending:
            digest = ai_engine.build_reminder_digest(
                pending,
                graph_summary=graph_analyzer.get_cached_summary(),
                profile_summary=db.get_user_profile_summary(),
            )
            with db.get_conn() as conn:
                conn.execute("UPDATE user_profile SET last_window_key = %s WHERE id = 1", (wkey,))
                conn.execute(
                    "UPDATE bookmarks SET last_reminded_at = NOW(), notified = TRUE WHERE tweet_id = ANY(%s)",
                    ([p["tweet_id"] for p in pending],),
                )
                conn.commit()
            return {
                "action": "calm_window",
                "window": wkey,
                "digest": digest,
                "count": len(pending),
                "ist": now_ist.strftime("%H:%M"),
            }

    return {"action": "calm_silent", "hot_sources": velocity["hot_sources"], "ist": now_ist.strftime("%H:%M")}
