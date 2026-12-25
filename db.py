from __future__ import annotations

import json
import re
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row

from config import settings

# Mapping from KG relation -> entity_type for clean normalized nodes
RELATION_TO_TYPE = {
    "PROVIDES": "resource",
    "REQUIRES": "requirement",
    "HOSTED_ON": "platform",
    "MENTIONS": "concept",
}


@contextmanager
def get_conn() -> Iterator[psycopg.Connection]:
    if not settings.DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set in .env")
    with psycopg.connect(settings.DATABASE_URL, row_factory=dict_row) as conn:
        yield conn


def format_vector(vec: list[float] | None) -> str | None:
    if not vec:
        return None
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def get_existing_tweet_ids(tweet_ids: list[str]) -> set[str]:
    if not tweet_ids:
        return set()
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT tweet_id FROM bookmarks WHERE tweet_id = ANY(%s)",
            (tweet_ids,),
        ).fetchall()
        return {r["tweet_id"] for r in rows}


def get_existing_canonical_urls(urls: list[str]) -> set[str]:
    clean = [u for u in urls if u]
    if not clean:
        return set()
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT canonical_url FROM bookmarks WHERE canonical_url = ANY(%s)",
            (clean,),
        ).fetchall()
        return {r["canonical_url"] for r in rows if r.get("canonical_url")}


def _upsert_kg_triples(conn: psycopg.Connection, tweet_id: str, triples: list[tuple[str, str]]) -> None:
    if not triples:
        return
    for rel_raw, name_raw in triples:
        rel = str(rel_raw or "MENTIONS").strip().upper()[:32]
        name = str(name_raw or "").strip()[:120]
        if not name or len(name) < 2:
            continue
        etype = RELATION_TO_TYPE.get(rel, "concept")
        row = conn.execute(
            """
            INSERT INTO kg_entities (name, entity_type)
            VALUES (%s, %s)
            ON CONFLICT (norm_name, entity_type)
            DO UPDATE SET name = EXCLUDED.name
            RETURNING id
            """,
            (name, etype),
        ).fetchone()
        if row:
            conn.execute(
                """
                INSERT INTO kg_edges (tweet_id, entity_id, relation)
                VALUES (%s, %s, %s)
                ON CONFLICT DO NOTHING
                """,
                (tweet_id, row["id"], rel),
            )


def upsert_bookmark(item: dict[str, Any]) -> None:
    sql = """
    INSERT INTO bookmarks (
        tweet_id, author_handle, author_name, text, tweet_url, urls, created_at,
        is_freebie, category, offer_title, offer_summary, action_steps, deadline,
        priority, status, notified, live_status, page_summary, verified_at,
        source, worthwhile_score, top_comments, personal_score, canonical_url, embedding
    ) VALUES (
        %(tweet_id)s, %(author_handle)s, %(author_name)s, %(text)s, %(tweet_url)s,
        %(urls)s::jsonb, %(created_at)s,
        %(is_freebie)s, %(category)s, %(offer_title)s, %(offer_summary)s,
        %(action_steps)s::jsonb, %(deadline)s,
        %(priority)s, %(status)s, %(notified)s, %(live_status)s, %(page_summary)s,
        %(verified_at)s, %(source)s, %(worthwhile_score)s, %(top_comments)s::jsonb,
        %(personal_score)s, %(canonical_url)s, %(embedding)s::vector
    )
    ON CONFLICT (tweet_id) DO UPDATE SET
        text = EXCLUDED.text,
        urls = EXCLUDED.urls,
        is_freebie = EXCLUDED.is_freebie,
        category = EXCLUDED.category,
        offer_title = EXCLUDED.offer_title,
        offer_summary = EXCLUDED.offer_summary,
        action_steps = EXCLUDED.action_steps,
        deadline = COALESCE(EXCLUDED.deadline, bookmarks.deadline),
        priority = EXCLUDED.priority,
        live_status = CASE WHEN EXCLUDED.live_status <> 'unverified' THEN EXCLUDED.live_status ELSE bookmarks.live_status END,
        page_summary = COALESCE(EXCLUDED.page_summary, bookmarks.page_summary),
        verified_at = COALESCE(EXCLUDED.verified_at, bookmarks.verified_at),
        worthwhile_score = GREATEST(bookmarks.worthwhile_score, EXCLUDED.worthwhile_score),
        top_comments = CASE WHEN jsonb_array_length(EXCLUDED.top_comments) > 0 THEN EXCLUDED.top_comments ELSE bookmarks.top_comments END,
        embedding = COALESCE(EXCLUDED.embedding, bookmarks.embedding);
    """
    payload = {
        "tweet_id": item["tweet_id"],
        "author_handle": item.get("author_handle", "unknown"),
        "author_name": item.get("author_name"),
        "text": item.get("text", ""),
        "tweet_url": item.get("tweet_url", ""),
        "urls": json.dumps(item.get("urls") or []),
        "created_at": item.get("created_at"),
        "is_freebie": bool(item.get("is_freebie", False)),
        "category": item.get("category") or "general",
        "offer_title": item.get("offer_title"),
        "offer_summary": item.get("offer_summary"),
        "action_steps": json.dumps(item.get("action_steps") or []),
        "deadline": item.get("deadline"),
        "priority": item.get("priority") or "low",
        "status": item.get("status") or ("todo" if item.get("is_freebie") else "none"),
        "notified": bool(item.get("notified", False)),
        "live_status": item.get("live_status") or "unverified",
        "page_summary": item.get("page_summary"),
        "verified_at": item.get("verified_at"),
        "source": item.get("source") or "bookmark",
        "worthwhile_score": int(item.get("worthwhile_score", 7)),
        "top_comments": json.dumps(item.get("top_comments") or []),
        "personal_score": float(item.get("personal_score", 5.0)),
        "canonical_url": item.get("canonical_url"),
        "embedding": format_vector(item.get("embedding")),
    }
    kg_triples = item.get("kg_triples") or []
    with get_conn() as conn:
        conn.execute(sql, payload)
        _upsert_kg_triples(conn, item["tweet_id"], kg_triples)
        conn.commit()


def update_page_verification(
    tweet_id: str,
    *,
    live_status: str,
    page_summary: str | None = None,
    deadline: str | None = None,
    extra_steps: list[str] | None = None,
    kg_triples: list[tuple[str, str]] | None = None,
) -> dict[str, Any] | None:
    """Update bookmark with live offer-page verification results."""
    with get_conn() as conn:
        cur = conn.execute(
            "SELECT action_steps, status FROM bookmarks WHERE tweet_id = %s",
            (tweet_id,),
        ).fetchone()
        if not cur:
            return None

        merged_steps = list(cur.get("action_steps") or [])
        for s in extra_steps or []:
            if s and s not in merged_steps:
                merged_steps.append(s)

        new_status = "expired" if live_status == "expired" else cur["status"]
        row = conn.execute(
            """
            UPDATE bookmarks
            SET live_status = %s,
                page_summary = COALESCE(%s, page_summary),
                deadline = COALESCE(%s, deadline),
                action_steps = %s::jsonb,
                status = %s,
                verified_at = NOW()
            WHERE tweet_id = %s
            RETURNING tweet_id, offer_title, live_status, status, deadline, tweet_url
            """,
            (live_status, page_summary, deadline, json.dumps(merged_steps[:8]), new_status, tweet_id),
        ).fetchone()
        if kg_triples:
            _upsert_kg_triples(conn, tweet_id, kg_triples)
        conn.commit()
        return row


def get_bookmark(tweet_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        return conn.execute(
            "SELECT * FROM bookmarks WHERE tweet_id = %s",
            (tweet_id,),
        ).fetchone()


def mark_notified(tweet_ids: list[str]) -> None:
    if not tweet_ids:
        return
    with get_conn() as conn:
        conn.execute(
            "UPDATE bookmarks SET notified = TRUE WHERE tweet_id = ANY(%s)",
            (tweet_ids,),
        )
        conn.commit()


def set_task_status(tweet_id: str, status: str) -> dict[str, Any] | None:
    if status not in ("todo", "done", "ignored", "expired", "none"):
        raise ValueError(f"Invalid status: {status}")
    with get_conn() as conn:
        row = conn.execute(
            """
            UPDATE bookmarks
            SET status = %s
            WHERE tweet_id = %s
            RETURNING tweet_id, offer_title, status, tweet_url
            """,
            (status, tweet_id),
        ).fetchone()
        conn.commit()
        return row


def update_top_comments(tweet_id: str, comments: list[dict[str, Any]]) -> None:
    if not comments:
        return
    with get_conn() as conn:
        conn.execute(
            "UPDATE bookmarks SET top_comments = %s::jsonb WHERE tweet_id = %s",
            (json.dumps(comments), tweet_id),
        )
        conn.commit()


def list_bookmarks_needing_comments(limit: int = 25) -> list[dict[str, Any]]:
    with get_conn() as conn:
        return conn.execute(
            """
            SELECT tweet_id, author_handle, offer_title
            FROM bookmarks
            WHERE source = 'bookmark' AND jsonb_array_length(top_comments) = 0
            ORDER BY is_freebie DESC, bookmarked_at DESC
            LIMIT %s
            """,
            (limit,),
        ).fetchall()


def pop_next_nudge_freebie() -> dict[str, Any] | None:
    """Pick 1 highest-priority pending freebie that hasn't been reminded recently, and stamp last_reminded_at."""
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT tweet_id, author_handle, text, offer_title, offer_summary, action_steps,
                   deadline, priority, status, live_status, page_summary, top_comments,
                   personal_score, worthwhile_score, source, category, tweet_url, urls, bookmarked_at
            FROM bookmarks
            WHERE is_freebie = TRUE AND status = 'todo' AND live_status <> 'expired'
            ORDER BY
                COALESCE(last_reminded_at, '1970-01-01'::timestamptz) ASC,
                personal_score DESC,
                CASE priority WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END
            LIMIT 1;
            """
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE bookmarks SET last_reminded_at = NOW() WHERE tweet_id = %s",
                (row["tweet_id"],),
            )
            conn.commit()
        return row


def list_pending_freebies(limit: int = 20, offset: int = 0) -> list[dict[str, Any]]:
    sql = """
    SELECT tweet_id, author_handle, text, offer_title, offer_summary, action_steps,
           deadline, priority, status, live_status, page_summary, top_comments,
           reply_verdict, verdict_reason, urgency_score,
           personal_score, worthwhile_score, source, tweet_url, urls, created_at, bookmarked_at
    FROM bookmarks
    WHERE is_freebie = TRUE AND status = 'todo'
      AND live_status <> 'expired'
      AND reply_verdict NOT IN ('bait', 'patched')
    ORDER BY
        CASE reply_verdict WHEN 'working' THEN 1 ELSE 2 END,
        urgency_score DESC,
        personal_score DESC,
        CASE priority WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END,
        bookmarked_at DESC
    LIMIT %s OFFSET %s;
    """
    with get_conn() as conn:
        return conn.execute(sql, (limit, offset)).fetchall()


def list_for_you(limit: int = 8, offset: int = 0) -> list[dict[str, Any]]:
    """Personalized top picks ranked by Vijay's timeline & feedback algorithm (excludes bait/patched)."""
    sql = """
    SELECT tweet_id, author_handle, text, offer_title, offer_summary, action_steps,
           deadline, priority, status, live_status, page_summary, top_comments,
           reply_verdict, verdict_reason, urgency_score,
           personal_score, worthwhile_score, source, category, tweet_url, urls, created_at, bookmarked_at
    FROM bookmarks
    WHERE is_freebie = TRUE
      AND status NOT IN ('done', 'ignored', 'expired')
      AND live_status <> 'expired'
      AND reply_verdict NOT IN ('bait', 'patched')
    ORDER BY
        CASE reply_verdict WHEN 'working' THEN 1 ELSE 2 END,
        personal_score DESC,
        COALESCE(created_at, bookmarked_at) DESC
    LIMIT %s OFFSET %s;
    """
    with get_conn() as conn:
        return conn.execute(sql, (limit, offset)).fetchall()


def get_user_profile_summary() -> str:
    with get_conn() as conn:
        row = conn.execute("SELECT profile_summary FROM user_profile WHERE id = 1").fetchone()
        return row["profile_summary"] if row and row.get("profile_summary") else ""


def get_project_pitch() -> str:
    with get_conn() as conn:
        row = conn.execute("SELECT project_pitch FROM user_profile WHERE id = 1").fetchone()
        if row and row.get("project_pitch"):
            return row["project_pitch"]
        return "PocketRadix — a CS undergrad part-time research project."


def get_search_mode() -> str:
    with get_conn() as conn:
        row = conn.execute("SELECT search_mode FROM user_profile WHERE id = 1").fetchone()
        mode = (row or {}).get("search_mode") or "ai"
        return mode if mode in ("ai", "db", "web", "bm") else "ai"


def set_search_mode(mode: str) -> str:
    clean = mode if mode in ("ai", "db", "web", "bm") else "ai"
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO user_profile (id, search_mode, updated_at)
            VALUES (1, %s, NOW())
            ON CONFLICT (id) DO UPDATE SET search_mode = EXCLUDED.search_mode, updated_at = NOW();
            """,
            (clean,),
        )
        conn.commit()
    return clean


def list_my_bookmarks(limit: int = 3, offset: int = 0) -> list[dict[str, Any]]:
    """Return exclusively Vijay's own synced X bookmarks (source = 'bookmark')."""
    sql = """
    SELECT tweet_id, author_handle, text, offer_title, offer_summary, action_steps,
           deadline, priority, status, live_status, page_summary, top_comments,
           personal_score, worthwhile_score, source, category, tweet_url, urls, bookmarked_at
    FROM bookmarks
    WHERE source = 'bookmark' AND status <> 'ignored'
    ORDER BY bookmarked_at DESC, personal_score DESC
    LIMIT %s OFFSET %s;
    """
    with get_conn() as conn:
        return conn.execute(sql, (limit, offset)).fetchall()


def structured_db_search(
    text_query: str,
    *,
    category: str | None = None,
    status: str | None = None,
    live_status: str | None = None,
    source: str | None = None,
    author: str | None = None,
    min_score: float | None = None,
    limit: int = 10,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Instant (<100ms, 0 LLM tokens) traditional SQL database search with power filters."""
    clauses = ["TRUE"]
    params: dict[str, Any] = {"limit": limit, "offset": offset}

    if category:
        clauses.append("lower(category) LIKE %(cat)s")
        params["cat"] = f"%{category.lower()}%"
    if status:
        clauses.append("lower(status) = %(status)s")
        params["status"] = status.lower()
    if live_status:
        clauses.append("lower(live_status) = %(live)s")
        params["live"] = live_status.lower()
    if source:
        clauses.append("lower(source) LIKE %(source)s")
        params["source"] = f"%{source.lower()}%"
    if author:
        clauses.append("lower(author_handle) LIKE %(author)s")
        params["author"] = f"%{author.lstrip('@').lower()}%"
    if min_score is not None:
        clauses.append("GREATEST(personal_score, worthwhile_score) >= %(min_score)s")
        params["min_score"] = min_score

    q = (text_query or "").strip()
    if q:
        clauses.append(
            "("
            "search_tsv @@ websearch_to_tsquery('english', %(q)s) "
            "OR text ILIKE %(like)s "
            "OR coalesce(offer_title, '') ILIKE %(like)s "
            "OR coalesce(offer_summary, '') ILIKE %(like)s "
            "OR top_comments::text ILIKE %(like)s "
            "OR word_similarity(%(q)s, coalesce(offer_title, '') || ' ' || text) > 0.28"
            ")"
        )
        params["q"] = q
        params["like"] = f"%{q}%"

    where_sql = " AND ".join(clauses)
    order_sql = (
        "ts_rank_cd(search_tsv, websearch_to_tsquery('english', %(q)s)) DESC, personal_score DESC, bookmarked_at DESC"
        if q
        else "personal_score DESC, bookmarked_at DESC"
    )

    sql = f"""
    SELECT tweet_id, author_handle, text, offer_title, offer_summary, action_steps,
           deadline, priority, status, live_status, page_summary, top_comments,
           personal_score, worthwhile_score, source, category, tweet_url, urls, bookmarked_at
    FROM bookmarks
    WHERE {where_sql}
    ORDER BY {order_sql}
    LIMIT %(limit)s OFFSET %(offset)s;
    """
    with get_conn() as conn:
        return conn.execute(sql, params).fetchall()


def set_project_pitch(pitch: str) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO user_profile (id, project_pitch, updated_at)
            VALUES (1, %s, NOW())
            ON CONFLICT (id) DO UPDATE SET project_pitch = EXCLUDED.project_pitch, updated_at = NOW();
            """,
            (pitch.strip()[:600],),
        )
        conn.commit()


def upsert_outreach_lead(lead: dict[str, Any]) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO outreach_leads (
                handle, user_id, display_name, company_or_role, reason,
                source_tweet_url, draft_message, priority_score, status, updated_at
            ) VALUES (
                %(handle)s, %(user_id)s, %(display_name)s, %(company_or_role)s, %(reason)s,
                %(source_tweet_url)s, %(draft_message)s, %(priority_score)s, 'pending', NOW()
            )
            ON CONFLICT (handle) DO UPDATE SET
                user_id = COALESCE(EXCLUDED.user_id, outreach_leads.user_id),
                reason = EXCLUDED.reason,
                source_tweet_url = COALESCE(EXCLUDED.source_tweet_url, outreach_leads.source_tweet_url),
                draft_message = EXCLUDED.draft_message,
                priority_score = GREATEST(outreach_leads.priority_score, EXCLUDED.priority_score),
                updated_at = NOW();
            """,
            lead,
        )
        conn.commit()


def list_outreach_leads(limit: int = 3, offset: int = 0) -> list[dict[str, Any]]:
    with get_conn() as conn:
        return conn.execute(
            """
            SELECT * FROM outreach_leads
            WHERE status = 'pending'
            ORDER BY priority_score DESC, updated_at DESC
            LIMIT %s OFFSET %s;
            """,
            (limit, offset),
        ).fetchall()


def set_outreach_status(handle: str, status: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            """
            UPDATE outreach_leads
            SET status = %s, updated_at = NOW()
            WHERE handle = %s
            RETURNING handle, company_or_role, status;
            """,
            (status, handle),
        ).fetchone()
        conn.commit()
        return row


def add_watchlist_handle(handle: str) -> str:
    clean = handle.strip().lstrip("@").lower()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO watchlist_accounts (handle) VALUES (%s) ON CONFLICT DO NOTHING",
            (clean,),
        )
        conn.commit()
    return clean


def list_watchlist_handles() -> list[dict[str, Any]]:
    with get_conn() as conn:
        return conn.execute("SELECT handle, last_tweet_id FROM watchlist_accounts ORDER BY added_at DESC").fetchall()


def update_watchlist_cursor(handle: str, last_tweet_id: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE watchlist_accounts SET last_tweet_id = %s WHERE handle = %s",
            (last_tweet_id, handle),
        )
        conn.commit()


def search_bookmarks(
    query: str,
    query_embedding: list[float] | None = None,
    limit: int = 8,
    only_freebies: bool = False,
    only_bookmarks: bool = False,
    since_hours: int | None = None,
    min_worthwhile: int | None = None,
    exclude_bad_verdicts: bool = True,
    allow_unmatched_fallback: bool = True,
    kg_entities: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Single-query 5-Signal Reciprocal Rank Fusion (RRF) Hybrid + 2-Hop Knowledge Graph Search
    (FTS + pg_trgm + KG 1-hop + KG 2-hop co-occurrence bridge + pgvector <0.42)
    with time-decay recency boost and bait/patched exclusion.
    """
    vec_str = format_vector(query_embedding)
    extra_parts = []
    if only_freebies:
        extra_parts.append("AND is_freebie = TRUE")
    if only_bookmarks:
        extra_parts.append("AND source = 'bookmark'")
    if exclude_bad_verdicts:
        extra_parts.append("AND reply_verdict NOT IN ('bait', 'patched') AND live_status <> 'expired'")
    if min_worthwhile is not None:
        extra_parts.append("AND worthwhile_score >= %(min_worthwhile)s")
    if since_hours is not None:
        extra_parts.append("AND COALESCE(created_at, bookmarked_at) >= NOW() - make_interval(hours => %(since_hours)s)")
    freebie_clause = " ".join(extra_parts)
    b_clause = (
        freebie_clause
        .replace("is_freebie", "b.is_freebie")
        .replace("source", "b.source")
        .replace("reply_verdict", "b.reply_verdict")
        .replace("live_status", "b.live_status")
        .replace("worthwhile_score", "b.worthwhile_score")
        .replace("created_at", "b.created_at")
        .replace("bookmarked_at", "b.bookmarked_at")
    )

    vec_cte = (
        f"""
    vec AS (
        SELECT tweet_id,
               ROW_NUMBER() OVER (ORDER BY embedding <=> %(vec)s::vector ASC) AS r
        FROM bookmarks
        WHERE embedding IS NOT NULL
          AND (embedding <=> %(vec)s::vector) < 0.42
          {freebie_clause}
        LIMIT 20
    ),"""
        if vec_str
        else ""
    )
    vec_union = (
        """
            UNION ALL
            SELECT tweet_id, 1.4 / (60 + r) AS score FROM vec"""
        if vec_str
        else ""
    )

    sql = f"""
    WITH fts AS (
        SELECT tweet_id,
               ROW_NUMBER() OVER (ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('english', %(q)s)) DESC) AS r
        FROM bookmarks
        WHERE search_tsv @@ websearch_to_tsquery('english', %(q)s) {freebie_clause}
        LIMIT 30
    ),
    trgm AS (
        SELECT tweet_id,
               ROW_NUMBER() OVER (
                   ORDER BY GREATEST(
                       word_similarity(%(q)s, coalesce(offer_title, '')),
                       word_similarity(%(q)s, text)
                   ) DESC
               ) AS r
        FROM bookmarks
        WHERE (
            word_similarity(%(q)s, coalesce(offer_title, '')) > 0.34
            OR word_similarity(%(q)s, text) > 0.34
            OR text ILIKE %(like)s
            OR offer_title ILIKE %(like)s
            OR top_comments::text ILIKE %(like)s
            OR coalesce(page_summary, '') ILIKE %(like)s
        ) {freebie_clause}
        LIMIT 30
    ),
    kg_seed AS (
        SELECT n.id
        FROM kg_entities n
        WHERE n.norm_name ILIKE %(like)s
           OR word_similarity(%(q)s, n.norm_name) > 0.34
           OR (CARDINALITY(%(kg_terms)s::text[]) > 0 AND n.norm_name = ANY(%(kg_terms)s::text[]))
        LIMIT 15
    ),
    kg_hop1 AS (
        SELECT e.tweet_id,
               ROW_NUMBER() OVER (ORDER BY COUNT(*) DESC) AS r
        FROM kg_edges e
        JOIN kg_seed s ON s.id = e.entity_id
        JOIN bookmarks b ON b.tweet_id = e.tweet_id
        WHERE TRUE {b_clause}
        GROUP BY e.tweet_id
        LIMIT 25
    ),
    kg_bridge_entities AS (
        SELECT e2.entity_id
        FROM kg_edges e2
        JOIN kg_hop1 h1 ON h1.tweet_id = e2.tweet_id
        WHERE e2.entity_id NOT IN (SELECT id FROM kg_seed)
        GROUP BY e2.entity_id
        HAVING COUNT(*) BETWEEN 1 AND 35
        ORDER BY COUNT(*) DESC
        LIMIT 10
    ),
    kg_hop2 AS (
        SELECT e3.tweet_id,
               ROW_NUMBER() OVER (ORDER BY COUNT(*) DESC) AS r
        FROM kg_edges e3
        JOIN kg_bridge_entities be ON be.entity_id = e3.entity_id
        JOIN bookmarks b ON b.tweet_id = e3.tweet_id
        WHERE e3.tweet_id NOT IN (SELECT tweet_id FROM kg_hop1)
          {b_clause}
        GROUP BY e3.tweet_id
        LIMIT 15
    ),{vec_cte}
    fused AS (
        SELECT tweet_id, SUM(score) AS rrf_score
        FROM (
            SELECT tweet_id, 1.2 / (60 + r) AS score FROM fts
            UNION ALL
            SELECT tweet_id, 0.9 / (60 + r) AS score FROM trgm
            UNION ALL
            SELECT tweet_id, 1.4 / (60 + r) AS score FROM kg_hop1
            UNION ALL
            SELECT tweet_id, 0.65 / (60 + r) AS score FROM kg_hop2{vec_union}
        ) signals
        GROUP BY tweet_id
    )
    SELECT b.tweet_id, b.author_handle, b.text, b.tweet_url, b.urls,
           b.is_freebie, b.category, b.offer_title, b.offer_summary,
           b.action_steps, b.deadline, b.priority, b.status,
           b.live_status, b.page_summary, b.top_comments, b.personal_score,
           b.worthwhile_score, b.reply_verdict, b.verdict_reason, b.urgency_score,
           b.source, b.created_at, b.bookmarked_at,
           (
             f.rrf_score
             + (0.012 / (1.0 + GREATEST(0.0, EXTRACT(EPOCH FROM (NOW() - COALESCE(b.created_at, b.bookmarked_at))) / 86400.0)))
             + CASE WHEN b.reply_verdict = 'working' THEN 0.008 ELSE 0.0 END
           ) AS score,
           COALESCE(
               (SELECT json_agg(e.relation || ':' || n.name)
                FROM kg_edges e
                JOIN kg_entities n ON n.id = e.entity_id
                WHERE e.tweet_id = b.tweet_id),
               '[]'::json
           ) AS kg_facts
    FROM fused f
    JOIN bookmarks b ON b.tweet_id = f.tweet_id
    ORDER BY score DESC, COALESCE(b.created_at, b.bookmarked_at) DESC
    LIMIT %(limit)s;
    """
    kg_terms = [re.sub(r"\s+", " ", e.strip().lower()) for e in (kg_entities or []) if e and e.strip()][:6]
    params = {
        "q": query,
        "like": f"%{query}%",
        "vec": vec_str,
        "limit": limit,
        "since_hours": since_hours,
        "min_worthwhile": min_worthwhile,
        "kg_terms": kg_terms,
    }
    with get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
        if rows or not allow_unmatched_fallback:
            return rows
        # Fallback: return most recent worthwhile items within the same window
        return conn.execute(
            f"""
            SELECT b.tweet_id, b.author_handle, b.text, b.tweet_url, b.urls,
                   b.is_freebie, b.category, b.offer_title, b.offer_summary,
                   b.action_steps, b.deadline, b.priority, b.status,
                   b.live_status, b.page_summary, b.top_comments, b.personal_score,
                   b.worthwhile_score, b.reply_verdict, b.verdict_reason, b.urgency_score,
                   b.source, b.created_at, b.bookmarked_at,
                   0.0 AS score,
                   COALESCE(
                       (SELECT json_agg(e.relation || ':' || n.name)
                        FROM kg_edges e
                        JOIN kg_entities n ON n.id = e.entity_id
                        WHERE e.tweet_id = b.tweet_id),
                       '[]'::json
                   ) AS kg_facts
            FROM bookmarks b
            WHERE TRUE {b_clause}
            ORDER BY COALESCE(b.created_at, b.bookmarked_at) DESC
            LIMIT %(limit)s;
            """,
            params,
        ).fetchall()


def query_knowledge_graph(topic: str, limit: int = 12) -> list[dict[str, Any]]:
    """Direct 1-hop Knowledge Graph lookup for /graph <topic>."""
    sql = """
    SELECT n.name AS entity, n.entity_type, e.relation,
           b.tweet_id, b.offer_title, b.priority, b.status, b.live_status, b.deadline, b.tweet_url
    FROM kg_entities n
    JOIN kg_edges e ON e.entity_id = n.id
    JOIN bookmarks b ON b.tweet_id = e.tweet_id
    WHERE n.norm_name ILIKE %s OR word_similarity(%s, n.norm_name) > 0.30
    ORDER BY word_similarity(%s, n.norm_name) DESC, b.bookmarked_at DESC
    LIMIT %s;
    """
    like = f"%{topic}%"
    with get_conn() as conn:
        return conn.execute(sql, (like, topic, topic, limit)).fetchall()


def list_by_source(source: str, limit: int = 12, offset: int = 0) -> list[dict[str, Any]]:
    sql = """
    SELECT tweet_id, author_handle, text, offer_title, offer_summary, action_steps,
           deadline, priority, status, live_status, page_summary, top_comments,
           worthwhile_score, personal_score, category, tweet_url, urls, bookmarked_at
    FROM bookmarks
    WHERE source = %s AND is_freebie = TRUE AND live_status <> 'expired' AND status <> 'ignored'
    ORDER BY personal_score DESC, bookmarked_at DESC
    LIMIT %s OFFSET %s;
    """
    with get_conn() as conn:
        return conn.execute(sql, (source, limit, offset)).fetchall()


def record_agent_run(
    agent_id: str,
    agent_name: str,
    emoji: str,
    *,
    status: str,
    scanned: int = 0,
    kept: int = 0,
    notified: int = 0,
    schedule_label: str = "Every 2h (24/7)",
    last_error: str | None = None,
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO agent_runs (
                agent_id, agent_name, emoji, schedule_label, status,
                last_scanned, last_kept, last_notified, total_runs, last_error, last_run_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 1, %s, NOW())
            ON CONFLICT (agent_id) DO UPDATE SET
                agent_name = EXCLUDED.agent_name,
                emoji = EXCLUDED.emoji,
                schedule_label = EXCLUDED.schedule_label,
                status = EXCLUDED.status,
                last_scanned = EXCLUDED.last_scanned,
                last_kept = EXCLUDED.last_kept,
                last_notified = EXCLUDED.last_notified,
                total_runs = agent_runs.total_runs + 1,
                last_error = EXCLUDED.last_error,
                last_run_at = NOW();
            """,
            (agent_id, agent_name, emoji, schedule_label, status, scanned, kept, notified, last_error),
        )
        conn.commit()


def get_agent_dashboard() -> list[dict[str, Any]]:
    """Return live telemetry + total DB finds per cloud agent."""
    with get_conn() as conn:
        return conn.execute(
            """
            SELECT a.*,
                   (SELECT COUNT(*) FROM bookmarks b WHERE b.source = a.agent_id AND b.live_status <> 'expired') AS total_items
            FROM agent_runs a
            ORDER BY a.agent_id;
            """
        ).fetchall()


def get_stats() -> dict[str, int]:
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COUNT(*) FILTER (WHERE source = 'bookmark') AS bookmarks_total,
                COUNT(*) FILTER (WHERE source = 'home_timeline') AS home_timeline,
                COUNT(*) FILTER (WHERE source IN ('agent_deals', 'agent_ai', 'agent_cloud', 'agent_vpn', 'agent_hw', 'agent_learn', 'agent_intel')) AS scouts_total,
                COUNT(*) FILTER (WHERE source = 'agent_ai') AS agent_ai,
                COUNT(*) FILTER (WHERE source = 'agent_cloud') AS agent_cloud,
                COUNT(*) FILTER (WHERE source = 'agent_vpn') AS agent_vpn,
                COUNT(*) FILTER (WHERE source = 'agent_hw') AS agent_hw,
                COUNT(*) FILTER (WHERE source = 'agent_learn') AS agent_learn,
                COUNT(*) FILTER (WHERE source = 'agent_grants') AS agent_grants,
                COUNT(*) FILTER (WHERE is_freebie) AS freebies,
                COUNT(*) FILTER (WHERE is_freebie AND status = 'todo' AND live_status <> 'expired') AS pending,
                COUNT(*) FILTER (WHERE is_freebie AND status = 'done') AS completed,
                COUNT(*) FILTER (WHERE live_status = 'active') AS verified_active,
                COUNT(*) FILTER (WHERE live_status = 'expired' OR status = 'expired') AS expired,
                COUNT(*) FILTER (WHERE jsonb_array_length(top_comments) > 0) AS with_comments,
                (SELECT COUNT(*) FROM kg_entities) AS kg_entities,
                (SELECT COUNT(*) FROM kg_edges) AS kg_edges,
                (SELECT COUNT(*) FROM agent_runs WHERE status = 'ok') AS active_agents
            FROM bookmarks;
            """
        ).fetchone()
        return {k: int(v or 0) for k, v in (row or {}).items()}
