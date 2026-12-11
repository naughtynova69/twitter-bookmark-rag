from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import ai_engine
import db
import graph_analyzer

IST = timezone(timedelta(hours=5, minutes=30))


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
            target_mins = hh * 60 + mm
            if abs(cur_mins - target_mins) <= 20:
                return f"{now_ist.strftime('%Y-%m-%d')}_{w}"
        except Exception:
            continue
    return None


def _pop_flash_sku() -> dict[str, Any] | None:
    """Find 1 unnotified, reply-verified WORKING, fast-expiring SKU (urgency >= 9)."""
    with db.get_conn() as conn:
        return conn.execute(
            """
            SELECT tweet_id, author_handle, text, offer_title, offer_summary, action_steps,
                   deadline, priority, status, live_status, page_summary, top_comments,
                   reply_verdict, verdict_reason, urgency_score,
                   personal_score, worthwhile_score, source, tweet_url, urls, created_at, bookmarked_at
            FROM bookmarks
            WHERE is_freebie = TRUE
              AND notified = FALSE
              AND status = 'todo'
              AND live_status <> 'expired'
              AND reply_verdict = 'working'
              AND urgency_score >= 9
            ORDER BY urgency_score DESC, personal_score DESC, bookmarked_at DESC
            LIMIT 1
            """
        ).fetchone()


def decide_notification(now_utc: datetime | None = None) -> dict[str, Any]:
    """
    Brain-friendly calm notification router:
      1) Quiet Hours -> silent (zero buzzing while sleeping).
      2) Flash Alert (max 1/hour) -> ONLY for verified-working, fast-expiring SKUs (urgency >= 9).
      3) Calm Window (9:30 AM / 2:30 PM / 8:30 PM IST) -> 1 clean bundled Jarvis briefing (once per window).
      4) Otherwise -> silent (zero brain overload!).
    """
    now_u = now_utc or datetime.now(timezone.utc)
    now_ist = now_u.astimezone(IST)
    cfg = get_calm_settings()

    if _is_quiet_now(now_ist, cfg["quiet_start_ist"], cfg["quiet_end_ist"]):
        return {"action": "quiet_hours", "ist": now_ist.strftime("%H:%M")}

    # 1. Check Flash Alert (strictly max 1 per hour, urgency >= 9, reply_verdict == 'working')
    last_flash = cfg.get("last_flash_at")
    flash_allowed = True
    if isinstance(last_flash, datetime):
        lf = last_flash if last_flash.tzinfo else last_flash.replace(tzinfo=timezone.utc)
        flash_allowed = (now_u - lf) >= timedelta(minutes=55)

    if flash_allowed:
        sku = _pop_flash_sku()
        if sku:
            with db.get_conn() as conn:
                conn.execute("UPDATE bookmarks SET notified = TRUE, last_reminded_at = NOW() WHERE tweet_id = %s", (sku["tweet_id"],))
                conn.execute("UPDATE user_profile SET last_flash_at = NOW() WHERE id = 1")
                conn.commit()
            return {"action": "flash_alert", "item": sku, "ist": now_ist.strftime("%H:%M")}

    # 2. Check Calm Window Briefing (bundled, once per scheduled window)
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

    return {"action": "calm_silent", "ist": now_ist.strftime("%H:%M")}
