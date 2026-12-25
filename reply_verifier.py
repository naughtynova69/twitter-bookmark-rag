from __future__ import annotations

import argparse
import json
import re
from typing import Any

import ai_engine
import db
import orchestrator

BAIT_PATTERNS = (
    r"\bcomment\s+[\"']?[a-z0-9]+[\"']?\s+(and\s+)?(i'?ll|i\s+will)\s+(dm|send)",
    r"\breply\s+[\"']?[a-z0-9]+[\"']?\s+(and\s+)?(i'?ll|i\s+will)\s+(dm|send)",
    r"\bfollow\s*\+\s*(rt|retweet|like)",
    r"\blike\s*(&|and|\+)\s*(rt|retweet)\s*(&|and|\+)\s*(comment|reply)",
    r"\bdrop\s+a\s+comment\s+to\s+get",
    r"\bmust\s+be\s+following\s+so\s+i\s+can\s+dm",
)
BAIT_REGEXES = [re.compile(p, re.IGNORECASE) for p in BAIT_PATTERNS]

REPLY_PATCHED_TERMS = (
    "patched", "fixed now", "no longer works", "doesn't work anymore", "doesnt work anymore",
    "code expired", "expired now", "already expired", "sold out", "out of stock", "dead link",
    "stopped working", "closed now", "ended",
)
REPLY_BAIT_TERMS = (
    "never got dm", "didn't get dm", "didnt get dm", "engagement bait", "farming", "scam", "fake", "clickbait",
)
REPLY_WORKING_TERMS = (
    "worked!", "it worked", "just claimed", "got the credit", "got $", "still working",
    "works for me", "worked for me", "claimed it", "redeemed", "legit!", "confirmed working",
    "can confirm", "just got mine", "got my credit", "activated it", "works great", "worked great",
    "successfully claimed", "vouch",
)
# Broader confirmation tokens used ONLY as a secondary gate when the LLM already voted 'working'
_LLM_WORKING_EVIDENCE_RE = re.compile(
    r"\b(work(?:s|ed|ing)|claim(?:ed)?|redeem(?:ed)?|got\s+(?:it|mine|my|the|\$)|"
    r"activat(?:ed|es)|confirm(?:ed)?|legit|vouch|receiv(?:ed)?|signed\s+up|applied\s+code)\b",
    re.IGNORECASE,
)
URGENT_TERMS = (
    "hurry", "before it's patched", "before patched", "limited spots", "first 100", "first 500",
    "ends today", "expires tonight", "24 hours only", "while it lasts", "fast before", "limited time",
)

# Offers gated behind paid Claude/OpenAI subscriptions OR Google Cloud $300 billing trials
# (Vijay does NOT have Claude/OpenAI subs, and his GCP billing account is currently blocked; Firebase Spark is still welcome!)
PAID_SUB_EXCLUSION_PATTERNS = (
    r"\bclaude\s+(pro|max|team|enterprise)\s+(users?|subscribers?|only|required|needed|plan)\b",
    r"\brequires?\s+(a\s+)?(claude\s+(pro|max)|chatgpt\s+(plus|pro|team)|openai\s+(plus|pro))\b",
    r"\b(chatgpt\s+(plus|pro)|openai\s+(plus|pro))\s+(users?|subscribers?|only|required|needed)\b",
    r"\bfor\s+(claude\s+(pro|max)|chatgpt\s+(plus|pro))\s+subscribers?\b",
    r"\b(google\s+cloud|gcp|vertex\s+ai)\s+(\$300|300\s*\$|300\s+free\s+credits?|free\s+trial\s+billing)\b",
    r"\b\$300\s+(free\s+)?(google\s+cloud|gcp|vertex\s+ai)\s+(credits?|trial)\b",
    r"\b(?:only\s+)?\$\s*(?:[3-9]|[1-9]\d+)\s*(?:/|per\s+)?(?:mo|month|yr|year)\b",
    r"\b(?:3[- ]month|first\s+\d+\s+months?)\s+\$\s*\d+\s*(?:deal|plan|offer|on\s+iphone)\b",
)
PAID_SUB_REGEXES = [re.compile(p, re.IGNORECASE) for p in PAID_SUB_EXCLUSION_PATTERNS]

# Pure non-deal chatter / hiring / pricing comparisons / memes that must never pollute timeline deals
NON_DEAL_CHATTER_PATTERNS = (
    r"\bwe'?re\s+hiring\b",
    r"\bremote\s+sprint\s+for\s+an?\s+ml\s+engineer\b",
    r"\b(pricing\s+breakdown|per\s+million\s+tokens?|input\s+\d+\s*元\s*output)\b",
    r"\bprompt\s+injection\b.*\bgithub\s+repo\b",
    r"\b(?:would\s+you\s+save|drowning\s+question|rome\s+wasn'?t\s+built)\b",
)
NON_DEAL_CHATTER_REGEXES = [re.compile(p, re.IGNORECASE) for p in NON_DEAL_CHATTER_PATTERNS]

# Consumer noise & irrelevant fluff (Vijay wants SWE / AI / VPS / Infra / Hardware / Grants ONLY)
CONSUMER_NOISE_PATTERNS = (
    r"\b(android|ios|iphone|ipad|mobile|steam|epic)\s+(games?|gaming|wallpaper|wallpapers|icon\s+pack|ringtone)\b",
    r"\b(wallpaper\s+app|wallpapers\s+free|icon\s+pack|macos\s+(skin|theme|interface)\s+for\s+windows)\b",
    r"\b(forex|memecoin|crypto\s+signals?|trading\s+setup|day\s+trading|options\s+signals?|nft\s+mint)\b",
    r"\b(photo\s+filter|selfie\s+app|camera\s+filter|lensprint|patterns\s+wallpaper|wacos)\b",
)
CONSUMER_NOISE_REGEXES = [re.compile(p, re.IGNORECASE) for p in CONSUMER_NOISE_PATTERNS]

# Accepted low-friction verification signals ($0, debit verification, $1 refundable hold, age verify)
LOW_FRICTION_FREE_TERMS = (
    "no credit card", "free tier", "100% free", "open source", "open-source", "free api",
    "free trial", "free subscription", "free credits", "debit card", "$1 hold", "1 dollar hold",
    "temporary hold", "refundable", "age verification", "free for students", "free for developers",
)


def is_excluded_paid_subscription(text: str) -> bool:
    """Reject offers requiring a paid Claude/OpenAI subscription or GCP $300 billing trial."""
    return any(rx.search(text or "") for rx in PAID_SUB_REGEXES)


def is_irrelevant_consumer_noise(text: str) -> bool:
    """Reject mobile games, wallpaper apps, OS skins, crypto/trading setups, and non-SWE consumer fluff."""
    return any(rx.search(text or "") for rx in CONSUMER_NOISE_REGEXES)


def is_non_deal_chatter(text: str) -> bool:
    """Reject hiring ads, memes, pricing breakdowns, and clear non-deal chatter."""
    return any(rx.search(text or "") for rx in NON_DEAL_CHATTER_REGEXES)


def days_until_deadline(deadline_str: str | None) -> float | None:
    """Parse common deadline formats ('Dec 12', '2026-12-16', 'today', 'tomorrow', '24h') -> days left."""
    from datetime import datetime, timezone

    if not deadline_str:
        return None
    low = deadline_str.strip().lower()
    if low in ("none", "null", "ongoing", "not specified", "n/a"):
        return None
    if any(k in low for k in ("today", "tonight", "24h", "24 hours", "few hours", "hours left")):
        return 0.5
    if "tomorrow" in low:
        return 1.0
    if "this week" in low or "7 days" in low:
        return 5.0

    now = datetime.now(timezone.utc)
    # ISO date YYYY-MM-DD
    m_iso = re.search(r"(\d{4})-(\d{2})-(\d{2})", low)
    if m_iso:
        try:
            dt = datetime(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)), tzinfo=timezone.utc)
            return max(0.0, (dt - now).total_seconds() / 86400.0)
        except Exception:
            pass
    # Month Day (e.g., Dec 12, December 16)
    months = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    }
    m_md = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+(\d{1,2})\b", low)
    if m_md:
        try:
            dt = datetime(now.year, months[m_md.group(1)], int(m_md.group(2)), tzinfo=timezone.utc)
            diff = (dt - now).total_seconds() / 86400.0
            if diff < -30:
                dt = dt.replace(year=now.year + 1)
                diff = (dt - now).total_seconds() / 86400.0
            return max(0.0, diff)
        except Exception:
            pass
    return None


def compute_deal_priority_score(item: dict[str, Any]) -> float:
    """
    Vijay's exact priority ranking:
      - Priority #1 (70% weight): Deal quality & SWE relevance (free, $1 hold/debit ok, working, non-paid-sub).
      - Priority #2 (30% weight): Deadline proximity (nearer deadline -> higher boost).
    Returns 0.0 if excluded (paid Claude/OpenAI sub required, bait, or patched).
    """
    txt = f"{item.get('offer_title') or ''} {item.get('offer_summary') or ''} {item.get('text') or ''}"
    if is_excluded_paid_subscription(txt) or is_irrelevant_consumer_noise(txt) or is_non_deal_chatter(txt):
        return 0.0
    if (item.get("reply_verdict") or "") in ("bait", "patched"):
        return 0.0
    if (item.get("live_status") or "") == "expired":
        return 0.0

    # Priority #1: Quality (0..10 scale)
    base_q = max(float(item.get("worthwhile_score") or 7.0), float(item.get("personal_score") or 7.0))
    if item.get("reply_verdict") == "working":
        base_q = min(10.0, base_q + 1.0)
    if item.get("live_status") == "active":
        base_q = min(10.0, base_q + 0.5)
    if any(t in txt.lower() for t in LOW_FRICTION_FREE_TERMS):
        base_q = min(10.0, base_q + 0.4)

    # Priority #2: Deadline Proximity (0..10 scale)
    days = days_until_deadline(item.get("deadline"))
    if days is None:
        deadline_score = 3.0
    elif days <= 1.0:
        deadline_score = 10.0
    elif days <= 3.0:
        deadline_score = 8.5
    elif days <= 7.0:
        deadline_score = 6.5
    elif days <= 14.0:
        deadline_score = 5.0
    else:
        deadline_score = 3.5

    return round((base_q * 0.70) + (deadline_score * 0.30), 2)


def heuristic_screen(text: str, top_comments: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """Fast 0-token detector for paid-sub exclusions, engagement bait, or clearly patched/confirmed replies."""
    tweet_txt = text or ""
    if is_excluded_paid_subscription(tweet_txt):
        return {
            "reply_verdict": "bait",
            "verdict_reason": "Excluded: requires paid Claude/OpenAI subscription",
            "urgency_score": 1,
        }
    if any(rx.search(tweet_txt) for rx in BAIT_REGEXES):
        return {
            "reply_verdict": "bait",
            "verdict_reason": "Engagement bait pattern (requires commenting/following for DM)",
            "urgency_score": 1,
        }

    comments = top_comments or []
    reply_blob = " ".join((c.get("text") or "").lower() for c in comments)
    if reply_blob:
        patched_hits = sum(1 for term in REPLY_PATCHED_TERMS if term in reply_blob)
        bait_hits = sum(1 for term in REPLY_BAIT_TERMS if term in reply_blob)
        working_hits = sum(1 for term in REPLY_WORKING_TERMS if term in reply_blob)

        if bait_hits >= 1 and working_hits == 0:
            return {
                "reply_verdict": "bait",
                "verdict_reason": "Replies flag this post as engagement bait/scam",
                "urgency_score": 1,
            }
        if patched_hits >= 1 and working_hits == 0:
            return {
                "reply_verdict": "patched",
                "verdict_reason": "Replies report this deal/method is patched or expired",
                "urgency_score": 1,
            }
        if working_hits >= 1 and patched_hits == 0:
            urgent = any(u in tweet_txt.lower() for u in URGENT_TERMS)
            return {
                "reply_verdict": "working",
                "verdict_reason": "Replies confirm this method/deal is actively working",
                "urgency_score": 9 if urgent else 8,
            }
    return None


VERIFY_REPLIES_SYSTEM = (
    "You audit tweets + their top replies for Vijay to separate REAL WORKING FREEBIES/METHODS from ENGAGEMENT BAIT or PATCHED/EXPIRED deals.\n"
    "STRICT RULES:\n"
    "- verdict='bait' if tweet asks people to comment/follow/RT for a DM or replies call it fake/bait/no DM.\n"
    "- verdict='patched' if replies say it is expired, patched, fixed, dead, or out of stock.\n"
    "- verdict='working' ONLY if ACTUAL REPLIES in the 'replies' array explicitly confirm trying, claiming, redeeming, or verifying the offer! "
    "NEVER return 'working' just because the tweet has a direct link, looks legit, or has neutral/unrelated/hype replies (e.g. 'waiting for X', 'cool', 'thanks', emojis).\n"
    "- verdict='unconfirmed' if 'replies' is empty [] OR replies are neutral/off-topic and do not explicitly confirm claiming it.\n"
    "- urgency (1-10): 9-10 ONLY if replies confirm a limited-time SKU/credit/VPS/method likely to expire fast; 6-8 normal good deal; 1-3 bait/patched.\n"
    'Return ONLY JSON: {"items":[{"id":"<tweet_id>","verdict":"working|unconfirmed|patched|bait","reason":"short 6-14 word reason","urgency":1-10}]}'
)


def verify_items_batch(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Verify a batch of tweets + their top replies using heuristics first, then 1 batched Orchestrator call."""
    results: dict[str, dict[str, Any]] = {}
    need_llm: list[dict[str, Any]] = []

    for it in items:
        tid = it["tweet_id"]
        fast = heuristic_screen(it.get("text") or "", it.get("top_comments") or [])
        if fast:
            results[tid] = fast
        else:
            need_llm.append(it)

    for i in range(0, len(need_llm), 8):
        chunk = need_llm[i : i + 8]
        payload = [
            {
                "id": it["tweet_id"],
                "txt": ai_engine._compact_text(it.get("text") or "", 340),
                "page": ai_engine._compact_text(it.get("page_summary") or "", 140),
                "replies": [
                    f"@{c.get('author','?')}: {ai_engine._compact_text(c.get('text') or '', 130)}"
                    for c in (it.get("top_comments") or [])[:4]
                ],
            }
            for it in chunk
        ]
        try:
            raw, _ = orchestrator.orchestrator_chat(
                VERIFY_REPLIES_SYSTEM,
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                json_mode=True,
                max_tokens=700,
            )
            parsed = ai_engine._extract_json(raw)
            by_id = {str(x.get("id")): x for x in (parsed.get("items") or []) if isinstance(x, dict) and x.get("id")}
            for it in chunk:
                tid = it["tweet_id"]
                row = by_id.get(tid) or {}
                verdict = str(row.get("verdict") or "unconfirmed").lower()
                if verdict not in ("working", "unconfirmed", "patched", "bait"):
                    verdict = "unconfirmed"
                # Hard guard: NEVER allow 'working' unless replies exist AND at least one reply has real confirmation evidence!
                comments = it.get("top_comments") or []
                reply_text = " ".join((c.get("text") or "") for c in comments)
                reason_str = str(row.get("reason") or "")[:180].strip() or None
                if verdict == "working" and (not comments or not _LLM_WORKING_EVIDENCE_RE.search(reply_text)):
                    verdict = "unconfirmed"
                    reason_str = "No reply explicitly confirmed claiming or testing this yet"
                urg = max(1, min(10, int(row.get("urgency") or (8 if verdict == "working" else 5))))
                results[tid] = {
                    "reply_verdict": verdict,
                    "verdict_reason": reason_str,
                    "urgency_score": urg,
                }
        except Exception:
            for it in chunk:
                results[it["tweet_id"]] = {
                    "reply_verdict": "unconfirmed",
                    "verdict_reason": None,
                    "urgency_score": 5,
                }

    return results


def persist_verdicts(items: list[dict[str, Any]], verdicts: dict[str, dict[str, Any]]) -> int:
    """Save reply verdicts to Neon `bookmarks` and update author reputation in `tracked_accounts`."""
    updated = 0
    with db.get_conn() as conn:
        for it in items:
            tid = it["tweet_id"]
            v = verdicts.get(tid)
            if not v:
                continue
            new_status_sql = (
                "CASE WHEN %s IN ('patched', 'bait') AND status = 'todo' THEN 'expired' ELSE status END"
            )
            conn.execute(
                f"""
                UPDATE bookmarks
                SET reply_verdict = %s,
                    verdict_reason = %s,
                    urgency_score = %s,
                    status = {new_status_sql}
                WHERE tweet_id = %s
                """,
                (v["reply_verdict"], v["verdict_reason"], v["urgency_score"], v["reply_verdict"], tid),
            )
            handle = (it.get("author_handle") or "").lstrip("@").lower()
            if handle and handle not in ("unknown", "hackernews", "github", "devto", "lowendbox", "vijay_upload") and not handle.startswith("r/"):
                w_inc = 1 if v["reply_verdict"] == "working" else 0
                b_inc = 1 if v["reply_verdict"] == "bait" else 0
                conn.execute(
                    """
                    UPDATE tracked_accounts
                    SET working_posts = working_posts + %s,
                        bait_posts = bait_posts + %s,
                        signal_score = GREATEST(0.5, LEAST(10.0, signal_score + (%s * 0.6) - (%s * 1.5))),
                        tier = CASE
                            WHEN (bait_posts + %s) >= 2 AND (working_posts + %s) = 0 THEN 'MUTED'
                            WHEN (signal_score + (%s * 0.6) - (%s * 1.5)) >= 8.2 THEN 'S'
                            WHEN (signal_score + (%s * 0.6) - (%s * 1.5)) >= 6.8 THEN 'A'
                            ELSE 'B'
                        END
                    WHERE handle = %s
                    """,
                    (w_inc, b_inc, w_inc, b_inc, b_inc, w_inc, w_inc, b_inc, w_inc, b_inc, handle),
                )
            updated += 1
        conn.commit()
    return updated


def backfill_verdicts(limit: int = 25) -> dict[str, int]:
    """Audit existing unconfirmed freebies in Neon."""
    with db.get_conn() as conn:
        rows = conn.execute(
            """
            SELECT tweet_id, author_handle, text, page_summary, top_comments
            FROM bookmarks
            WHERE is_freebie = TRUE AND reply_verdict = 'unconfirmed'
            ORDER BY bookmarked_at DESC
            LIMIT %s
            """,
            (limit,),
        ).fetchall()
    if not rows:
        return {"checked": 0, "working": 0, "bait": 0, "patched": 0}
    verdicts = verify_items_batch(rows)
    persist_verdicts(rows, verdicts)
    counts = {"checked": len(rows), "working": 0, "bait": 0, "patched": 0}
    for v in verdicts.values():
        rv = v["reply_verdict"]
        if rv in counts:
            counts[rv] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify tweets + replies for working methods vs. bait/patched")
    parser.add_argument("--backfill", type=int, default=20)
    args = parser.parse_args()
    print("[reply_verifier]", backfill_verdicts(limit=args.backfill))


if __name__ == "__main__":
    main()
