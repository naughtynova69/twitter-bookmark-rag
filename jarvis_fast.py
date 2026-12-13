from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import db

# ---------------------------------------------------------------------------
# 1. Zero-LLM Deterministic Text Compressor (agy-fast style: <2ms, 50-70% cut)
# ---------------------------------------------------------------------------
_TRACKING_PARAMS = {
    "s", "t", "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "ref", "ref_src", "ref_url", "fbclid", "gclid", "mc_cid", "mc_eid", "si", "feature",
}

_BOILERPLATE_PATTERNS = [
    re.compile(r"\b(bookmark this|save this|retweet|rt if you|follow me for more|drop a comment|comment ['\"]?\w+['\"]? below|like & rt|like and rt|a thread|thread below)\b[^.!?\n]*[.!?]?", re.I),
    re.compile(r"👇+|🧵+|🔥{2,}|🚀{2,}|💰{2,}|🚨{2,}|✨{2,}"),
    re.compile(r"(?:#\w+\s*){3,}"),  # 3+ hashtag spam chains
    re.compile(r"\|[-:\s|]+\|"),      # markdown table dividers
]


def clean_url(url: str) -> str:
    """Strip tracking parameters while keeping meaningful query params (like ?id= or ?v=)."""
    if not url:
        return ""
    try:
        parts = urlsplit(url.strip())
        if not parts.scheme:
            return url.strip()
        kept = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False) if k.lower() not in _TRACKING_PARAMS]
        return urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), urlencode(kept), ""))
    except Exception:
        return url.strip()


def compress_text(text: str, max_chars: int = 320) -> str:
    """
    Deterministic zero-token compressor:
    - Strips tracking query params from inline URLs
    - Removes X engagement boilerplate, hashtag chains, emoji spam, markdown table noise
    - Deduplicates repeated lines/sentences
    - Truncates cleanly at word boundary
    """
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    # Clean inline URLs
    s = re.sub(r"https?://\S+", lambda m: clean_url(m.group(0)), s)
    for pat in _BOILERPLATE_PATTERNS:
        s = pat.sub(" ", s)

    # Deduplicate near-identical lines
    seen_sigs: set[str] = set()
    kept_lines: list[str] = []
    for line in s.split("\n"):
        cleaned = re.sub(r"\s+", " ", line).strip(" -•|")
        if not cleaned or len(cleaned) < 2:
            continue
        sig = re.sub(r"[^a-z0-9]", "", cleaned.lower())[:48]
        if sig and sig in seen_sigs:
            continue
        if sig:
            seen_sigs.add(sig)
        kept_lines.append(cleaned)

    out = " ".join(kept_lines)
    out = re.sub(r"\s+", " ", out).strip()
    if len(out) > max_chars:
        cut = out[:max_chars].rsplit(" ", 1)[0]
        out = (cut if len(cut) > max_chars * 0.6 else out[:max_chars]) + "…"
    return out


def _dedup_comments(comments: list[dict[str, Any]], max_items: int = 2) -> str:
    """Keep only unique, high-signal replies (drops 'nice!', 'thanks!', 'link?' noise)."""
    if not comments:
        return ""
    out: list[str] = []
    seen_words: list[set[str]] = []
    for c in comments:
        txt = compress_text(str(c.get("text") or ""), 110)
        if len(txt) < 12:
            continue
        words = set(re.findall(r"[a-z0-9]{3,}", txt.lower()))
        if not words:
            continue
        # Jaccard dedup against already-kept comments
        if any(len(words & prev) / max(1, len(words | prev)) > 0.7 for prev in seen_words):
            continue
        seen_words.append(words)
        out.append(f"@{c.get('author','?')}:{txt}")
        if len(out) >= max_items:
            break
    return " | ".join(out)


def _age_tag(ts: Any) -> str:
    if not isinstance(ts, datetime):
        return "?"
    now = datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    hrs = max(0, int((now - ts).total_seconds() // 3600))
    if hrs < 1:
        return "<1h"
    if hrs < 24:
        return f"{hrs}h"
    return f"{hrs // 24}d"


def compress_items_for_llm(
    items: list[dict[str, Any]],
    *,
    max_items: int = 12,
    text_budget: int = 220,
    include_comments: bool = True,
) -> tuple[str, dict[str, Any]]:
    """
    Pack N bookmarks/deals into ultra-dense structured lines for single-request LLM synthesis.
    Returns (compressed_block, stats_dict) with exact raw vs compressed char telemetry.
    """
    raw_chars = 0
    lines: list[str] = []
    for idx, b in enumerate(items[:max_items], 1):
        raw_chars += (
            len(str(b.get("text") or ""))
            + len(str(b.get("offer_summary") or ""))
            + len(str(b.get("page_summary") or ""))
            + sum(len(str(c.get("text") or "")) for c in (b.get("top_comments") or [])[:4])
        )
        age = _age_tag(b.get("created_at") or b.get("bookmarked_at"))
        q = b.get("_deal_rank") or b.get("worthwhile_score") or b.get("personal_score") or 5
        verdict = b.get("reply_verdict") or "unconf"
        live = b.get("live_status") or "?"
        dl = b.get("deadline") or "-"
        title = compress_text(str(b.get("offer_title") or ""), 75)
        body = compress_text(str(b.get("offer_summary") or b.get("text") or ""), text_budget)
        steps = "; ".join(compress_text(str(s), 60) for s in (b.get("action_steps") or [])[:3])
        url = clean_url(str(b.get("tweet_url") or ""))
        extra_parts: list[str] = []
        if steps:
            extra_parts.append(f"Act:{steps}")
        if b.get("page_summary"):
            extra_parts.append(f"Page:{compress_text(str(b['page_summary']), 100)}")
        if b.get("verdict_reason"):
            extra_parts.append(f"Check:{compress_text(str(b['verdict_reason']), 80)}")
        if include_comments and b.get("top_comments"):
            cm = _dedup_comments(b["top_comments"], max_items=2)
            if cm:
                extra_parts.append(f"Replies:{cm}")
        if b.get("kg_facts"):
            extra_parts.append(f"KG:{','.join(str(k) for k in b['kg_facts'][:3])}")

        header = f"[{idx}|@{b.get('author_handle','?')}|{age}|q:{float(q):.1f}|dl:{dl}|v:{verdict}|live:{live}]"
        line = f"{header} {title} :: {body}"
        if extra_parts:
            line += " :: " + " :: ".join(extra_parts)
        if url:
            line += f" :: {url}"
        lines.append(line)

    packed = "\n".join(lines)
    comp_chars = len(packed)
    ratio = round((1.0 - (comp_chars / max(1, raw_chars))) * 100.0, 1) if raw_chars else 0.0
    return packed, {
        "items": len(lines),
        "raw_chars": raw_chars,
        "compressed_chars": comp_chars,
        "saved_pct": max(0.0, ratio),
    }


# ---------------------------------------------------------------------------
# 2. Neon Persistent Cache + Requesty Daily Budget Guard + Latency Telemetry
# ---------------------------------------------------------------------------
_tables_ready = False


def ensure_tables() -> None:
    global _tables_ready
    if _tables_ready:
        return
    with db.get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                response_text TEXT NOT NULL,
                provider TEXT NOT NULL DEFAULT 'cache',
                hits INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                expires_at TIMESTAMPTZ NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_llm_cache_exp ON llm_cache (expires_at);

            CREATE TABLE IF NOT EXISTS api_budget (
                day_utc DATE NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                calls INTEGER NOT NULL DEFAULT 0,
                total_latency_ms BIGINT NOT NULL DEFAULT 0,
                saved_chars BIGINT NOT NULL DEFAULT 0,
                cache_hits INTEGER NOT NULL DEFAULT 0,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY (day_utc, provider, model)
            );

            CREATE TABLE IF NOT EXISTS orchestrator_directives (
                id INTEGER PRIMARY KEY DEFAULT 1,
                directive_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                provider TEXT NOT NULL DEFAULT '',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                expires_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );

            CREATE TABLE IF NOT EXISTS chat_history (
                id BIGSERIAL PRIMARY KEY,
                chat_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            CREATE INDEX IF NOT EXISTS idx_chat_history_cid ON chat_history (chat_id, id DESC);
            """
        )
        conn.commit()
    _tables_ready = True


def _make_cache_key(scope: str, payload: str) -> str:
    norm = re.sub(r"\s+", " ", (payload or "").strip().lower())
    return hashlib.sha256(f"{scope}::{norm}".encode("utf-8")).hexdigest()[:32]


def cache_get(scope: str, payload: str) -> tuple[str, str] | None:
    """Return (response_text, provider) if fresh cache hit exists (<30ms, 0 API calls)."""
    try:
        ensure_tables()
        ck = _make_cache_key(scope, payload)
        with db.get_conn() as conn:
            row = conn.execute(
                """
                UPDATE llm_cache
                SET hits = hits + 1
                WHERE cache_key = %s AND expires_at > NOW()
                RETURNING response_text, provider
                """,
                (ck,),
            ).fetchone()
            conn.commit()
        if row:
            record_api_call("cache", scope, latency_ms=15, cache_hit=True)
            return str(row["response_text"]), f"cache:{row['provider']}"
    except Exception:
        pass
    return None


def cache_set(scope: str, payload: str, response_text: str, provider: str, ttl_minutes: int = 20) -> None:
    if not response_text or len(response_text.strip()) < 10:
        return
    try:
        ensure_tables()
        ck = _make_cache_key(scope, payload)
        with db.get_conn() as conn:
            conn.execute(
                """
                INSERT INTO llm_cache (cache_key, scope, response_text, provider, expires_at)
                VALUES (%s, %s, %s, %s, NOW() + make_interval(mins => %s))
                ON CONFLICT (cache_key) DO UPDATE SET
                    response_text = EXCLUDED.response_text,
                    provider = EXCLUDED.provider,
                    created_at = NOW(),
                    expires_at = EXCLUDED.expires_at
                """,
                (ck, scope, response_text, provider, max(1, int(ttl_minutes))),
            )
            # Opportunistic cleanup of expired rows
            conn.execute("DELETE FROM llm_cache WHERE expires_at < NOW() - INTERVAL '1 day'")
            conn.commit()
    except Exception:
        pass


def get_requesty_daily_used() -> int:
    """Return total Requesty calls made today (UTC) across ALL Requesty free models combined."""
    try:
        ensure_tables()
        with db.get_conn() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(calls), 0) AS used
                FROM api_budget
                WHERE day_utc = (NOW() AT TIME ZONE 'UTC')::date
                  AND provider = 'requesty'
                """
            ).fetchone()
            return int((row or {}).get("used") or 0)
    except Exception:
        return 0


def can_use_requesty(*, interactive: bool = False, hard_cap: int = 180, cron_cap: int = 145) -> tuple[bool, int]:
    """
    Enforce Requesty's 200 req/day org-level limit with safety buffers:
    - Background crons stop at 145/200 so 55/day stay reserved for Vijay's live commands.
    - Interactive commands stop at 180/200 so we never hit hard 429s.
    """
    used = get_requesty_daily_used()
    limit = hard_cap if interactive else cron_cap
    return used < limit, used


def record_api_call(
    provider: str,
    model: str,
    *,
    latency_ms: int = 0,
    saved_chars: int = 0,
    cache_hit: bool = False,
) -> None:
    try:
        ensure_tables()
        with db.get_conn() as conn:
            conn.execute(
                """
                INSERT INTO api_budget (day_utc, provider, model, calls, total_latency_ms, saved_chars, cache_hits, updated_at)
                VALUES ((NOW() AT TIME ZONE 'UTC')::date, %s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (day_utc, provider, model) DO UPDATE SET
                    calls = api_budget.calls + EXCLUDED.calls,
                    total_latency_ms = api_budget.total_latency_ms + EXCLUDED.total_latency_ms,
                    saved_chars = api_budget.saved_chars + EXCLUDED.saved_chars,
                    cache_hits = api_budget.cache_hits + EXCLUDED.cache_hits,
                    updated_at = NOW()
                """,
                (
                    provider,
                    model[:80],
                    0 if cache_hit else 1,
                    max(0, int(latency_ms)),
                    max(0, int(saved_chars)),
                    1 if cache_hit else 0,
                ),
            )
            conn.commit()
    except Exception:
        pass


def get_fleet_telemetry() -> dict[str, Any]:
    """Return today's Requesty budget, provider latencies, and cache savings for /stats & /agents."""
    try:
        ensure_tables()
        with db.get_conn() as conn:
            rows = conn.execute(
                """
                SELECT provider, model, calls, total_latency_ms, saved_chars, cache_hits
                FROM api_budget
                WHERE day_utc = (NOW() AT TIME ZONE 'UTC')::date
                ORDER BY calls DESC, cache_hits DESC
                """
            ).fetchall()
        req_used = sum(int(r["calls"]) for r in rows if r["provider"] == "requesty")
        nim_used = sum(int(r["calls"]) for r in rows if r["provider"] == "nvidia_nim")
        gem_used = sum(int(r["calls"]) for r in rows if r["provider"] == "gemini")
        groq_used = sum(int(r["calls"]) for r in rows if r["provider"] == "groq")
        cf_used = sum(int(r["calls"]) for r in rows if r["provider"] == "cloudflare")
        cache_hits = sum(int(r["cache_hits"]) for r in rows)
        saved_chars = sum(int(r["saved_chars"]) for r in rows)
        avg_lat: dict[str, int] = {}
        for p in ("requesty", "nvidia_nim", "gemini", "groq", "cloudflare", "cache"):
            p_rows = [r for r in rows if r["provider"] == p]
            tot_c = sum(int(r["calls"]) + int(r["cache_hits"]) for r in p_rows)
            tot_ms = sum(int(r["total_latency_ms"]) for r in p_rows)
            if tot_c > 0:
                avg_lat[p] = int(tot_ms / tot_c)
        return {
            "requesty_used": req_used,
            "requesty_cap": 180,
            "requesty_org_limit": 200,
            "nim_calls": nim_used,
            "gemini_calls": gem_used,
            "groq_calls": groq_used,
            "cf_calls": cf_used,
            "cache_hits": cache_hits,
            "saved_chars": saved_chars,
            "avg_latency_ms": avg_lat,
        }
    except Exception:
        return {
            "requesty_used": 0,
            "requesty_cap": 180,
            "requesty_org_limit": 200,
            "nim_calls": 0,
            "gemini_calls": 0,
            "groq_calls": 0,
            "cf_calls": 0,
            "cache_hits": 0,
            "saved_chars": 0,
            "avg_latency_ms": {},
        }


def get_cached_directive() -> dict[str, Any] | None:
    try:
        ensure_tables()
        with db.get_conn() as conn:
            row = conn.execute(
                """
                SELECT directive_json, provider, created_at
                FROM orchestrator_directives
                WHERE id = 1 AND expires_at > NOW()
                """
            ).fetchone()
        if row and row.get("directive_json"):
            data = dict(row["directive_json"])
            data["_provider"] = row.get("provider") or ""
            return data
    except Exception:
        pass
    return None


def save_directive(directive: dict[str, Any], provider: str, ttl_hours: int = 4) -> None:
    try:
        ensure_tables()
        with db.get_conn() as conn:
            conn.execute(
                """
                INSERT INTO orchestrator_directives (id, directive_json, provider, created_at, expires_at)
                VALUES (1, %s::jsonb, %s, NOW(), NOW() + make_interval(hours => %s))
                ON CONFLICT (id) DO UPDATE SET
                    directive_json = EXCLUDED.directive_json,
                    provider = EXCLUDED.provider,
                    created_at = NOW(),
                    expires_at = EXCLUDED.expires_at
                """,
                (json.dumps(directive), provider, max(1, int(ttl_hours))),
            )
            conn.commit()
    except Exception:
        pass


def append_chat_turn(chat_id: int | str, role: str, content: str) -> None:
    """Persist short-term Telegram conversation memory (keeps last 10 messages per chat)."""
    if not content:
        return
    try:
        ensure_tables()
        cid = str(chat_id)
        with db.get_conn() as conn:
            conn.execute(
                "INSERT INTO chat_history (chat_id, role, content) VALUES (%s, %s, %s)",
                (cid, role, content[:1400]),
            )
            conn.execute(
                """
                DELETE FROM chat_history
                WHERE chat_id = %s AND id NOT IN (
                    SELECT id FROM chat_history WHERE chat_id = %s ORDER BY id DESC LIMIT 10
                )
                """,
                (cid, cid),
            )
            conn.commit()
    except Exception:
        pass


def get_recent_chat(chat_id: int | str, limit: int = 6) -> list[dict[str, str]]:
    """Return recent chat turns (within last 2 hours) in chronological order."""
    try:
        ensure_tables()
        with db.get_conn() as conn:
            rows = conn.execute(
                """
                SELECT role, content FROM chat_history
                WHERE chat_id = %s AND created_at >= NOW() - INTERVAL '2 hours'
                ORDER BY id DESC LIMIT %s
                """,
                (str(chat_id), limit),
            ).fetchall()
        return [{"role": str(r["role"]), "content": str(r["content"])} for r in reversed(rows)]
    except Exception:
        return []
