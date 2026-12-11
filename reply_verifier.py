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
)
URGENT_TERMS = (
    "hurry", "before it's patched", "before patched", "limited spots", "first 100", "first 500",
    "ends today", "expires tonight", "24 hours only", "while it lasts", "fast before", "limited time",
)


def heuristic_screen(text: str, top_comments: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """Fast 0-token detector for obvious engagement bait or clearly patched/confirmed replies."""
    tweet_txt = text or ""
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
    "Rules:\n"
    "- verdict='bait' if tweet asks people to comment/follow/RT for a DM or replies call it fake/bait/no DM.\n"
    "- verdict='patched' if replies say it is expired, patched, fixed, dead, or out of stock.\n"
    "- verdict='working' if replies confirm claiming it OR tweet gives a direct verifiable link/promo code with zero bait.\n"
    "- verdict='unconfirmed' if unclear.\n"
    "- urgency (1-10): 9-10 ONLY if it is a verified working limited-time SKU/credit/method likely to be patched or expire fast; 6-8 normal good deal; 1-3 bait/patched.\n"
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
                urg = max(1, min(10, int(row.get("urgency") or (8 if verdict == "working" else 5))))
                results[tid] = {
                    "reply_verdict": verdict,
                    "verdict_reason": str(row.get("reason") or "")[:180].strip() or None,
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
