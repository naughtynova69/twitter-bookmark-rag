from __future__ import annotations

import argparse
import json
from typing import Any

import ai_engine
import db
import orchestrator

DRAFT_SYSTEM = (
    "You help Vijay (a CS undergrad & part-time researcher) write concise, genuine, respectful 2-3 sentence "
    "outreach messages to DevRel leads, founders, or grant coordinators who publicly post about free API/GPU credits or grants.\n"
    "Rules:\n"
    "- Sound 100% human, polite, specific to their post, and brief (under 240 characters so it fits cleanly in a DM).\n"
    "- Briefly introduce Vijay (CS undergrad, part-time researcher) and mention his project naturally.\n"
    "- Never sound pushy, spammy, or robotic.\n"
    'Return ONLY JSON: {"company_or_role":"short label","reason":"1-line why relevant","draft":"<2-3 sentence DM under 240 chars>"}'
)


def generate_leads_from_db(limit: int = 12) -> int:
    """
    Read-only lead discovery from Vijay's synced bookmarks & cloud scout finds:
    Finds high-signal authors posting about free credits, research grants, or developer programs,
    and drafts tailored PocketRadix outreach messages for Vijay to review & send with 1 click.
    """
    pitch = db.get_project_pitch()
    with db.get_conn() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT ON (b.author_handle)
                b.author_handle, b.author_name, b.offer_title, b.offer_summary,
                b.text, b.tweet_url, b.personal_score, b.category
            FROM bookmarks b
            LEFT JOIN outreach_leads l ON lower(l.handle) = lower(b.author_handle)
            WHERE l.handle IS NULL
              AND b.is_freebie = TRUE
              AND b.author_handle NOT LIKE 'r/%%'
              AND b.author_handle NOT IN ('unknown', 'hackernews', 'github', 'devto', 'lowendbox')
              AND b.category IN ('credits', 'ai_credits', 'cloud_credits', 'hackathon', 'grant', 'research_credits', 'freebie', 'tool')
            ORDER BY b.author_handle, b.personal_score DESC, b.bookmarked_at DESC
            LIMIT %s;
            """,
            (limit,),
        ).fetchall()

    created = 0
    for r in rows:
        user_prompt = (
            f"Vijay's project: {pitch}\n"
            f"Contact: @{r['author_handle']} ({r.get('author_name') or r['author_handle']})\n"
            f"Their post: {r.get('offer_title') or ''} — {(r.get('text') or '')[:300]}"
        )
        try:
            raw, _ = orchestrator.orchestrator_chat(DRAFT_SYSTEM, user_prompt, json_mode=True, max_tokens=260)
            data = ai_engine._extract_json(raw)
            draft = str(data.get("draft") or "").strip()
            if not draft:
                continue
            db.upsert_outreach_lead(
                {
                    "handle": r["author_handle"].lstrip("@"),
                    "user_id": None,
                    "display_name": r.get("author_name") or r["author_handle"],
                    "company_or_role": str(data.get("company_or_role") or r.get("category") or "AI/Dev Credits")[:80],
                    "reason": str(data.get("reason") or r.get("offer_title") or "Posted about free credits/grants")[:200],
                    "source_tweet_url": r["tweet_url"],
                    "draft_message": draft[:320],
                    "priority_score": float(r.get("personal_score") or 7.5),
                }
            )
            created += 1
        except Exception:
            continue
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PocketRadix outreach leads & drafts from Neon DB")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    n = generate_leads_from_db(limit=args.limit)
    print(f"[outreach] drafted={n}")


if __name__ == "__main__":
    main()
