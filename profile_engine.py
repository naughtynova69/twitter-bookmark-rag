from __future__ import annotations

import argparse
import asyncio
import json
import re
from collections import Counter
from typing import Any

import db
import sync_bookmarks

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "your", "you", "are", "have",
    "free", "just", "here", "will", "about", "what", "when", "how", "more", "all",
    "can", "use", "get", "new", "now", "one", "out", "into", "over", "https", "http",
    "com", "www", "status", "twitter", "tweet", "check", "sign", "click", "open",
}


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\-\+\.#]{2,24}", (text or "").lower())
    return [w for w in words if w not in STOPWORDS and not w.isdigit()]


async def _fetch_timeline_signals() -> list[str]:
    """Read Vijay's recent X likes and own tweets/replies via COOKIES_JSON (read-only)."""
    texts: list[str] = []
    try:
        from twikit import Client

        cookie_file = sync_bookmarks._normalize_cookies_source()
        client = Client("en-US")
        client.load_cookies(str(cookie_file))
        me = await client.user()
        if not me:
            return texts

        # Recent likes (strongest interest signal on X!)
        try:
            likes = await me.get_tweets("Likes", count=30)
            for t in likes or []:
                txt = getattr(t, "full_text", None) or getattr(t, "text", None) or ""
                if txt:
                    texts.append(txt)
        except Exception:
            pass

        # Own recent tweets/replies
        try:
            own = await me.get_tweets("Tweets", count=20)
            for t in own or []:
                txt = getattr(t, "full_text", None) or getattr(t, "text", None) or ""
                if txt:
                    texts.append(txt)
        except Exception:
            pass
    except Exception:
        pass
    return texts


def rebuild_user_profile(timeline_texts: list[str] | None = None) -> dict[str, Any]:
    """
    Build Vijay's personalized affinity vector from:
      1) X timeline activity (recent likes & tweets) -> weight 2.0
      2) His own bookmarks + KG entities            -> weight 1.5
      3) Telegram 'done' completions                -> weight +3.0
      4) Telegram 'ignored' dismissals              -> negative penalty
    Then re-scores `personal_score` for every item in Neon Postgres!
    """
    pos_counts: Counter[str] = Counter()
    neg_counts: Counter[str] = Counter()

    for txt in timeline_texts or []:
        for tok in _tokenize(txt):
            pos_counts[tok] += 2.0

    with db.get_conn() as conn:
        rows = conn.execute(
            """
            SELECT b.tweet_id, b.source, b.status, b.category, b.offer_title, b.text,
                   COALESCE(
                       (SELECT json_agg(n.norm_name)
                        FROM kg_edges e JOIN kg_entities n ON n.id = e.entity_id
                        WHERE e.tweet_id = b.tweet_id),
                       '[]'::json
                   ) AS entities
            FROM bookmarks b
            """
        ).fetchall()

        for r in rows:
            ents = [str(e).lower() for e in (r.get("entities") or []) if e]
            cat = (r.get("category") or "").lower()
            if r["status"] == "ignored":
                for e in ents:
                    neg_counts[e] += 2.0
                if cat and cat != "general":
                    neg_counts[cat] += 1.0
                continue

            weight = 0.0
            if r["status"] == "done":
                weight = 3.0
            elif r["source"] == "bookmark":
                weight = 1.5

            if weight > 0:
                for e in ents:
                    pos_counts[e] += weight
                if cat and cat != "general":
                    pos_counts[cat] += weight * 0.8
                for tok in _tokenize(r.get("offer_title") or ""):
                    pos_counts[tok] += weight * 0.4

        max_pos = max(pos_counts.values()) if pos_counts else 1.0
        topic_weights = {k: round(v / max_pos, 3) for k, v in pos_counts.most_common(60)}
        max_neg = max(neg_counts.values()) if neg_counts else 1.0
        ignored_topics = {k: round(v / max_neg, 3) for k, v in neg_counts.most_common(30)}

        top_str = ", ".join(list(topic_weights.keys())[:15])
        summary = f"Top interests (from X likes, bookmarks & Telegram feedback): {top_str}"

        conn.execute(
            """
            INSERT INTO user_profile (id, topic_weights, ignored_topics, profile_summary, updated_at)
            VALUES (1, %s::jsonb, %s::jsonb, %s, NOW())
            ON CONFLICT (id) DO UPDATE SET
                topic_weights = EXCLUDED.topic_weights,
                ignored_topics = EXCLUDED.ignored_topics,
                profile_summary = EXCLUDED.profile_summary,
                updated_at = NOW();
            """,
            (json.dumps(topic_weights), json.dumps(ignored_topics), summary),
        )

        # Re-score every active item's `personal_score`
        items = conn.execute(
            """
            SELECT b.tweet_id, b.worthwhile_score, b.priority, b.deadline, b.live_status,
                   b.category, b.offer_title, b.text,
                   COALESCE(
                       (SELECT json_agg(n.norm_name)
                        FROM kg_edges e JOIN kg_entities n ON n.id = e.entity_id
                        WHERE e.tweet_id = b.tweet_id),
                       '[]'::json
                   ) AS entities
            FROM bookmarks b
            """
        ).fetchall()

        updates: list[tuple[float, str]] = []
        for it in items:
            ents = [str(e).lower() for e in (it.get("entities") or []) if e]
            toks = set(ents) | set(_tokenize((it.get("offer_title") or "") + " " + (it.get("text") or "")[:200]))
            cat = (it.get("category") or "").lower()
            if cat:
                toks.add(cat)

            matched_pos = sorted((topic_weights[t] for t in toks if t in topic_weights), reverse=True)[:4]
            affinity = sum(matched_pos) / max(1, len(matched_pos)) if matched_pos else 0.15

            matched_neg = [ignored_topics[t] for t in toks if t in ignored_topics]
            penalty = min(2.5, sum(matched_neg))

            urgency = 0.0
            if it.get("deadline"):
                urgency += 1.2
            if it.get("priority") == "high":
                urgency += 0.8
            if it.get("live_status") == "active":
                urgency += 0.6

            base = float(it.get("worthwhile_score") or 7)
            score = round(max(0.0, min(10.0, 0.45 * base + 3.5 * affinity + urgency - penalty)), 2)
            updates.append((score, it["tweet_id"]))

        if updates:
            with conn.cursor() as cur:
                cur.executemany("UPDATE bookmarks SET personal_score = %s WHERE tweet_id = %s", updates)
        conn.commit()

    return {
        "top_topics": list(topic_weights.keys())[:15],
        "scored_items": len(updates),
        "timeline_posts_read": len(timeline_texts or []),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild Vijay's personalized interest profile from X timeline + DB")
    parser.add_argument("--no-timeline", action="store_true", help="Skip fetching X likes/tweets (DB feedback only)")
    args = parser.parse_args()
    timeline = [] if args.no_timeline else asyncio.run(_fetch_timeline_signals())
    res = rebuild_user_profile(timeline)
    print(f"[profile] timeline_posts={res['timeline_posts_read']} scored={res['scored_items']} top={res['top_topics'][:10]}")


if __name__ == "__main__":
    main()
