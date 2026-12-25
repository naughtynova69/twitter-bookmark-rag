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
            "calm_windows": list(row.get("calm_windows") or ["07:00", "14:00", "20:00"]),
            "quiet_start_ist": int(row.get("quiet_start_ist") if row.get("quiet_start_ist") is not None else 0),
            "quiet_end_ist": int(row.get("quiet_end_ist") if row.get("quiet_end_ist") is not None else 7),
            "last_flash_at": row.get("last_flash_at"),
            "last_window_key": row.get("last_window_key") or "",
        }
    return {
        "calm_windows": ["07:00", "14:00", "20:00"],
        "quiet_start_ist": 0,
        "quiet_end_ist": 7,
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


def _is_fresh_enough_for_alert(item: dict[str, Any], score: float, days_left: float | None) -> bool:
    """
    Vijay's Freshness Rule:
    - Default: strict <= 24 hours old (by real tweet `created_at`).
    - Exception: up to 7 days old ONLY IF an explicit future deadline has NOT passed
      AND quality is elite (>= 8.5) AND verified working/live!
    - Bookmarks (already seen by Vijay on X): ONLY alert if deadline is <= 48h away!
    """
    now = datetime.now(timezone.utc)
    ts = item.get("created_at") or item.get("bookmarked_at")
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        age_hours = (now - ts).total_seconds() / 3600.0
    else:
        age_hours = 999.0

    # Never re-alert tweets Vijay already saw & bookmarked himself, unless deadline <= 48h!
    if item.get("source") == "bookmark":
        return days_left is not None and 0.0 <= days_left <= 2.0

    if age_hours <= 24.0:
        return True

    # 7-day exception for active future-deadline elite deals
    if age_hours <= 168.0 and days_left is not None and days_left >= 0.0 and score >= 8.5:
        if item.get("reply_verdict") == "working" or item.get("live_status") == "active":
            return True
    return False


def _fetch_ranked_worthwhile_deals(limit: int = 12) -> list[dict[str, Any]]:
    """
    Pull unnotified worthwhile deals/frameworks across Home Timeline + S-Tier Radar + 6 Agents
    (excluding already-bookmarked tweets unless deadline <= 48h),
    enforcing strict 24h max tweet age (or <=7d future-deadline elite exception),
    filtering out paid Claude/OpenAI subs, GCP $300 billing, consumer junk & bait/patched.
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
              AND is_freebie = TRUE
              AND worthwhile_score >= 8
              AND status NOT IN ('done', 'ignored', 'expired')
              AND live_status <> 'expired'
              AND reply_verdict NOT IN ('bait', 'patched')
              AND COALESCE(created_at, bookmarked_at) >= NOW() - INTERVAL '7 days'
            ORDER BY COALESCE(created_at, bookmarked_at) DESC
            LIMIT 60
            """
        ).fetchall()

    ranked: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        score = reply_verifier.compute_deal_priority_score(item)
        if score < 7.4:
            continue
        days_left = reply_verifier.days_until_deadline(item.get("deadline"))
        if not _is_fresh_enough_for_alert(item, score, days_left):
            continue
        item["_deal_rank"] = score
        item["_days_left"] = days_left
        ranked.append(item)

    ranked.sort(key=lambda x: (x["_deal_rank"], x.get("worthwhile_score", 0)), reverse=True)
    return ranked[:limit]


DOMAIN_LABELS = {
    "home_timeline": "⚡ X Home Timeline (Live)",
    "agent_ai": "🤖 AI & ML",
    "agent_cloud": "☁️ VPS, Cloud & Infra",
    "agent_vpn": "🛡 VPN & Privacy",
    "agent_hw": "🔧 Hardware & IoT",
    "agent_learn": "📚 SWE & Learning",
    "agent_grants": "🏆 Hackathons & Grants",
    "radar_account": "📡 S/A-Tier Account Radar",
    "bookmark": "🔖 Your X Bookmarks",
}


def build_overnight_7am_report(hours: int = 8) -> dict[str, Any]:
    """
    Compile everything gathered by the 6 cloud agents + bookmark sync during the
    12:00 AM – 7:00 AM IST overnight shift, grouped by domain with:
      - Quality score (Priority #1)
      - Deadline (Priority #2)
      - Fact-check truth verdict (reply check + live page check)
      - Count of bait/patched/expired traps blocked overnight
    """
    with db.get_conn() as conn:
        rows = conn.execute(
            """
            SELECT tweet_id, author_handle, text, offer_title, offer_summary, action_steps,
                   deadline, priority, status, live_status, page_summary, top_comments,
                   reply_verdict, verdict_reason, urgency_score,
                   personal_score, worthwhile_score, source, category, tweet_url, urls, created_at, bookmarked_at
            FROM bookmarks
            WHERE bookmarked_at >= NOW() - make_interval(hours => %s)
            ORDER BY bookmarked_at DESC
            """,
            (hours,),
        ).fetchall()

    blocked_bait = 0
    blocked_dead = 0
    by_domain: dict[str, list[dict[str, Any]]] = {}

    for r in rows:
        item = dict(r)
        rv = (item.get("reply_verdict") or "unconfirmed").lower()
        blob = f"{item.get('offer_title','')} {item.get('text','')}"
        if (
            rv == "bait"
            or not item.get("is_freebie")
            or reply_verifier.is_excluded_paid_subscription(blob)
            or reply_verifier.is_irrelevant_consumer_noise(blob)
            or reply_verifier.is_non_deal_chatter(blob)
        ):
            blocked_bait += 1
            continue
        if rv == "patched" or item.get("live_status") == "expired":
            blocked_dead += 1
            continue

        score = reply_verifier.compute_deal_priority_score(item)
        if score < 7.4:
            continue
        days_left = reply_verifier.days_until_deadline(item.get("deadline"))
        if not _is_fresh_enough_for_alert(item, score, days_left):
            continue
        item["_deal_rank"] = score
        dom = DOMAIN_LABELS.get(item.get("source") or "", "🌐 Open Web & Scouts")
        by_domain.setdefault(dom, []).append(item)

    lines = [
        "🌅 <b>Good Morning, Sir — 7:00 AM Overnight Intelligence Report (12 AM – 7 AM IST)</b>",
        f"<i>Scanned overnight: {len(rows)} items · Blocked: {blocked_bait} bait/paid-sub, {blocked_dead} patched/expired</i>\n",
    ]

    kept_ids: list[str] = []
    if not by_domain:
        lines.append("All quiet overnight, Sir — your 6 cloud agents kept scanning and blocked low-signal noise, with no new high-priority deals since midnight.")
    else:
        # Fast 2s Gemini 3.5 Flash Executive Morning Brief -> Groq fallback (never times out on Vercel!)
        try:
            import ai_engine
            import jarvis_fast
            import orchestrator

            flat_overnight = [it for grp in by_domain.values() for it in grp]
            flat_overnight.sort(key=lambda x: x["_deal_rank"], reverse=True)
            packed, comp_stats = jarvis_fast.compress_items_for_llm(flat_overnight, max_items=15, text_budget=140, include_comments=False)
            sys_p = (
                "You are JARVIS giving Vijay a 2-sentence morning executive summary of overnight verified SWE/AI/VPS/Grants deals. "
                "Plain Telegram HTML only (<b>/<i>, no markdown tables). Highlight the #1 highest-quality/urgent item to claim first."
            )
            usr_p = f"Overnight compressed finds ({comp_stats['items']} items):\n{packed}"
            gem = orchestrator.gemini_chat(sys_p, usr_p, max_tokens=260, temperature=0.2, thinking_budget=0)
            brief = gem[0] if gem else ai_engine._chat(sys_p, usr_p, tier="smart", temperature=0.2, max_tokens=260)
            if brief:
                lines.append(f"🧠 <b>Jarvis Morning Brief:</b> {brief.strip()}\n")
        except Exception:
            pass
        for dom, items in by_domain.items():
            items.sort(key=lambda x: x["_deal_rank"], reverse=True)
            lines.append(f"<b>{dom} ({len(items)})</b>")
            for it in items[:4]:
                kept_ids.append(it["tweet_id"])
                rv = (it.get("reply_verdict") or "unconfirmed").lower()
                live = (it.get("live_status") or "unverified").lower()
                if rv == "working":
                    truth = "✅ Confirmed Working (replies)"
                elif live == "active":
                    truth = "🟢 Live Page Verified"
                else:
                    truth = "⚪ Unconfirmed (check tweet)"
                if it.get("verdict_reason"):
                    truth += f" — {it['verdict_reason'][:90]}"
                dl = it.get("deadline") or "No deadline"
                lines.append(
                    f"• <b>{it.get('offer_title') or 'Deal'}</b> "
                    f"(<i>Quality {it['_deal_rank']:.1f}/10 · Deadline: {dl}</i>)\n"
                    f"  Fact-check: {truth}\n"
                    f"  🔗 {it['tweet_url']}"
                )
            lines.append("")

    return {
        "text": "\n".join(lines).strip(),
        "kept_ids": kept_ids,
        "total_scanned": len(rows),
        "blocked_bait": blocked_bait,
        "blocked_dead": blocked_dead,
    }


def decide_notification(now_utc: datetime | None = None) -> dict[str, Any]:
    """
    Vijay's Dynamic One-Man-Army SWE Notification Engine:
      1) Quiet Sleep Hours (00:00–07:00 IST) -> silent on Telegram while all 6 cloud agents keep harvesting 24/7.
      2) Sharp 7:00 AM IST -> Comprehensive Overnight Report (12 AM – 7 AM) grouped by domain with Quality, Deadline & Fact-Check.
      3) Active Working Hours (07:00–23:59 IST):
         - Up to 5 worthwhile deals/frameworks per hour (default budget).
         - Dynamic Surge Mode: >= 8.5/10 deals bypass the hourly cap immediately!
         - Strictly ranked by Priority #1 (Quality) -> Priority #2 (Nearest Deadline).
      4) Daytime Calm Windows (14:00 & 20:00 IST) -> clean Jarvis rollup digest if no flash batch fired.
    """
    now_u = now_utc or datetime.now(timezone.utc)
    now_ist = now_u.astimezone(IST)
    cfg = get_calm_settings()

    if _is_quiet_now(now_ist, cfg["quiet_start_ist"], cfg["quiet_end_ist"]):
        return {"action": "quiet_hours", "ist": now_ist.strftime("%H:%M")}

    # Sharp 7:00 AM IST Overnight Intelligence Report (fires strictly once between 07:00 and 07:50 IST)
    overnight_key = f"{now_ist.strftime('%Y-%m-%d')}_07:00_overnight"
    if now_ist.hour == 7 and now_ist.minute <= 50 and cfg.get("last_window_key") != overnight_key:
        rep = build_overnight_7am_report(hours=8)
        with db.get_conn() as conn:
            conn.execute("UPDATE user_profile SET last_window_key = %s WHERE id = 1", (overnight_key,))
            if rep["kept_ids"]:
                conn.execute(
                    "UPDATE bookmarks SET notified = TRUE, last_reminded_at = NOW() WHERE tweet_id = ANY(%s)",
                    (rep["kept_ids"],),
                )
            conn.commit()
        return {
            "action": "overnight_7am",
            "report_html": rep["text"],
            "kept": len(rep["kept_ids"]),
            "ist": now_ist.strftime("%H:%M"),
        }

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
