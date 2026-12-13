from __future__ import annotations

import asyncio
import os
import re
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

import ai_engine
import db
import graph_analyzer
import public_harvester

EXA_API_KEY = os.getenv("EXA_API_KEY", "").strip()
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"}


# ---------------------------------------------------------------------------
# MODE 1: Traditional Structured Database Search (0 LLM tokens, <100ms)
# Supports filters: cat:vps status:todo live:active source:bookmark by:@user min:8
# ---------------------------------------------------------------------------
FILTER_RE = re.compile(r"\b(cat|category|status|live|source|by|author|min):([^\s]+)", re.IGNORECASE)


def parse_db_query(raw_query: str) -> dict[str, Any]:
    filters: dict[str, Any] = {}

    def _capture(m: re.Match[str]) -> str:
        k, v = m.group(1).lower(), m.group(2).strip()
        if k in ("cat", "category"):
            filters["category"] = v
        elif k == "status":
            filters["status"] = v
        elif k == "live":
            filters["live_status"] = v
        elif k == "source":
            filters["source"] = v
        elif k in ("by", "author"):
            filters["author"] = v.lstrip("@")
        elif k == "min":
            try:
                filters["min_score"] = float(v)
            except ValueError:
                pass
        return ""

    text_part = re.sub(r"\s+", " ", FILTER_RE.sub(_capture, raw_query or "")).strip()
    filters["text_query"] = text_part
    return filters


def traditional_db_search(raw_query: str, limit: int = 10, offset: int = 0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    parsed = parse_db_query(raw_query)
    rows = db.structured_db_search(
        parsed["text_query"],
        category=parsed.get("category"),
        status=parsed.get("status"),
        live_status=parsed.get("live_status"),
        source=parsed.get("source"),
        author=parsed.get("author"),
        min_score=parsed.get("min_score"),
        limit=limit,
        offset=offset,
    )
    return rows, parsed


def _detect_since_hours(question: str) -> int | None:
    """Detect strict recency intent: 'latest/today/24h/new' -> 24 hours; 'this week' -> 168h."""
    low = (question or "").lower()
    if any(k in low for k in ("latest", "today", "24h", "24 hours", "past day", "last day", "just dropped", "newest", "fresh", "recent")):
        return 24
    if any(k in low for k in ("this week", "past week", "last 7 days")):
        return 168
    return None


# ---------------------------------------------------------------------------
# MODE 2: AI Prompt / Exa-Style Neural RAG Search (Neon RRF + KG + Graphify)
# ---------------------------------------------------------------------------
def ai_prompt_search(
    question: str,
    only_bookmarks: bool = False,
    *,
    deep: bool = False,
    chat_history: list[dict[str, str]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Intent-Aware High-Speed Jarvis Assistant + Strict Vault Retrieval:
      - NEVER dumps random unrelated bookmarks when nothing genuinely matches!
      - Checks recent conversation history so follow-ups actually make sense.
      - Runs query expansion (CF 8B), 384-dim pgvector embedding (CF bge-small),
        and User Profile concurrently.
      - deep=False -> Gemini 3.5 Flash (2.0s, 1M ctx) -> Groq Qwen 3.8 27B fallback.
      - deep=True  -> Gemini 3.8 Flash (5.5s, 1M ctx) -> NIM Nemotron-3-Ultra -> Requesty.
    """
    from concurrent.futures import ThreadPoolExecutor
    import jarvis_fast

    has_history = bool(chat_history)
    # Tier-0 Ultra-Fast Pre-Retrieval Cache ONLY for stateless non-conversational queries
    fast_scope = f"prompt_{'deep' if deep else 'live'}_{'bm' if only_bookmarks else 'all'}"
    if not has_history:
        fast_hit = jarvis_fast.cache_get(fast_scope, question)
        if fast_hit:
            return fast_hit[0], []

    # Fast conversational check: greetings / short chat / pure meta questions skip vault search completely!
    q_low = (question or "").strip().lower()
    _VAULT_HINTS = (
        "bookmark", "deal", "freebie", "free", "vps", "server", "credit", "grant", "hackathon",
        "promo", "coupon", "vpn", "api", "tool", "repo", "tweet", "latest", "today", "24h",
        "saved", "vault", "oracle", "gemini", "groq", "gpu", "cloud", "course", "hardware", "iot",
    )
    skip_vault = (
        not only_bookmarks
        and not deep
        and len(q_low.split()) <= 6
        and not any(h in q_low for h in _VAULT_HINTS)
    )

    since_hours = _detect_since_hours(question)
    if skip_vault:
        p_sum = db.get_user_profile_summary()
        answer = ai_engine.rag_answer(
            question,
            [],
            profile_summary=p_sum,
            deep=False,
            chat_history=chat_history,
        )
        return answer, []

    with ThreadPoolExecutor(max_workers=4) as pool:
        f_exp = pool.submit(ai_engine.expand_search_query, question)
        f_vec = pool.submit(ai_engine.embed_text, question)
        f_kg = pool.submit(graph_analyzer.get_cached_summary)
        f_prof = pool.submit(db.get_user_profile_summary)
        expanded = f_exp.result()
        q_vec = f_vec.result()
        g_sum = f_kg.result()
        p_sum = f_prof.result()

    directive = jarvis_fast.get_cached_directive() or {}
    weights = directive.get("rag_sort_weights") or {}
    w_working = float(weights.get("working_bonus", 0.10))
    top_k = 12 if deep else 5

    def _collect(hours: int | None, min_w: int | None) -> list[dict[str, Any]]:
        # Single fast Neon round-trip using expanded keywords (falls back to raw question if needed)
        q_str = (expanded.get("keywords") or question or "").strip()
        rows = db.search_bookmarks(
            q_str,
            q_vec,
            limit=10 if deep else 6,
            only_bookmarks=only_bookmarks,
            since_hours=hours,
            min_worthwhile=min_w,
            exclude_bad_verdicts=True,
            allow_unmatched_fallback=False,
            kg_entities=expanded.get("entities") or [],
        )
        if not rows and q_str.lower() != question.lower():
            rows = db.search_bookmarks(
                question,
                q_vec,
                limit=10 if deep else 6,
                only_bookmarks=only_bookmarks,
                since_hours=hours,
                min_worthwhile=min_w,
                exclude_bad_verdicts=True,
                allow_unmatched_fallback=False,
                kg_entities=expanded.get("entities") or [],
            )
        return sorted(
            rows,
            key=lambda r: (
                (1.0 + w_working) if r.get("reply_verdict") == "working" else 1.0,
                float(r.get("score") or 0),
                (r.get("created_at") or r.get("bookmarked_at")).timestamp() if (r.get("created_at") or r.get("bookmarked_at")) else 0,
            ),
            reverse=True,
        )[:top_k]

    window_note = ""
    if since_hours == 24:
        fresh_24h = _collect(hours=24, min_w=7)
        if len(fresh_24h) >= 3:
            matches = fresh_24h
            window_note = " (Strictly verified worthwhile items from the last 24 hours; bait & patched excluded)"
        else:
            top_recent = _collect(hours=168, min_w=7)
            merged: dict[str, dict[str, Any]] = {m["tweet_id"]: m for m in fresh_24h}
            for m in top_recent:
                if m["tweet_id"] not in merged:
                    merged[m["tweet_id"]] = m
            matches = list(merged.values())[:top_k]
            window_note = (
                f" (Found {len(fresh_24h)} match(es) in last 24h, {len(matches)} total in last 7 days)"
            )
    else:
        matches = _collect(hours=since_hours, min_w=None)

    scope_note = " (Searching ONLY Vijay's own X bookmarks)" if only_bookmarks else ""
    answer = ai_engine.rag_answer(
        question + scope_note + window_note,
        matches,
        graph_summary=g_sum,
        profile_summary=p_sum,
        deep=deep,
        chat_history=chat_history,
    )
    if not has_history and matches:
        ttl = 15 if since_hours == 24 else 60
        jarvis_fast.cache_set(fast_scope, question, answer, "deep" if deep else "live", ttl_minutes=ttl)
    return answer, matches


# ---------------------------------------------------------------------------
# MODE 3: Google-Like Live Web + Personal Index Search (Exa API or $0 Open Stack)
# ---------------------------------------------------------------------------
async def _exa_web_search(query: str, limit: int = 6) -> list[dict[str, str]]:
    if not EXA_API_KEY:
        return []
    try:
        async with httpx.AsyncClient(timeout=12.0) as hc:
            r = await hc.post(
                "https://api.exa.ai/search",
                headers={"x-api-key": EXA_API_KEY, "Content-Type": "application/json"},
                json={"query": query, "numResults": limit, "type": "auto", "contents": {"highlights": {"numSentences": 2}}},
            )
            if r.status_code != 200:
                return []
            out = []
            for item in r.json().get("results") or []:
                url = item.get("url") or ""
                hl = " ".join(item.get("highlights") or [])
                out.append(
                    {
                        "source": "Exa Neural",
                        "title": (item.get("title") or url)[:100],
                        "url": url,
                        "domain": urlparse(url).netloc.lstrip("www."),
                        "snippet": (hl or item.get("text") or "")[:180],
                    }
                )
            return out
    except Exception:
        return []


async def _ddg_web_search(query: str, limit: int = 5) -> list[dict[str, str]]:
    """$0 zero-API-key Google-like web search via DuckDuckGo HTML endpoint."""
    out: list[dict[str, str]] = []
    try:
        async with httpx.AsyncClient(timeout=10.0, headers=HEADERS, follow_redirects=True) as hc:
            r = await hc.post("https://html.duckduckgo.com/html/", data={"q": query})
            if r.status_code != 200:
                return out
            soup = BeautifulSoup(r.text, "html.parser")
            for res in soup.select(".result")[:limit]:
                a = res.select_one("a.result__a")
                snip = res.select_one(".result__snippet")
                if not a:
                    continue
                href = a.get("href") or ""
                if not href.startswith("http"):
                    continue
                out.append(
                    {
                        "source": "Web",
                        "title": a.get_text(" ", strip=True)[:100],
                        "url": href,
                        "domain": urlparse(href).netloc.lstrip("www."),
                        "snippet": (snip.get_text(" ", strip=True) if snip else "")[:180],
                    }
                )
    except Exception:
        pass
    return out


async def google_style_search(query: str, limit: int = 8, save_to_rag: bool = True) -> dict[str, Any]:
    """
    Multi-Agent Live Web Research + Personal Neon RAG Ingestion:
      - Agent A: Open Web (Exa Neural API if EXA_API_KEY set, else $0 DuckDuckGo)
      - Agent B: Developer & Launch Radar (Hacker News Algolia + Dev.to)
      - Agent C: Open-Source & Community (GitHub Search API + Reddit JSON)
      - Vault:   Your Neon 4-Signal RRF + Knowledge Graph index
    Fresh live discoveries are auto-saved into Neon Postgres (`source='web_research'`, deduped by URL)
    so Jarvis permanently remembers everything he researches, then synthesizes a human Jarvis briefing!
    """
    from datetime import datetime, timezone

    since_hours = _detect_since_hours(query)
    local_rows = db.search_bookmarks(query, None, limit=4, since_hours=since_hours)
    local_hits = [
        {
            "source": "Your Vault",
            "title": (r.get("offer_title") or r["text"][:70]).strip(),
            "url": r["tweet_url"],
            "domain": "x.com (Saved)",
            "snippet": (r.get("offer_summary") or r["text"])[:200],
            "raw_row": r,
        }
        for r in local_rows
    ]

    # Run 3 specialized web sub-agents concurrently (~1.2s total)
    agent_a = _exa_web_search(query, limit=4) if EXA_API_KEY else _ddg_web_search(query, limit=4)
    agent_b_hn = public_harvester.fetch_hn(query, limit=3, since_hours=since_hours)
    agent_c_gh = public_harvester.fetch_github(query, limit=2)
    agent_c_rd = public_harvester.fetch_reddit(["LocalLLaMA", "selfhosted"], limit=2)

    res_a, res_hn, res_gh, res_rd = await asyncio.gather(
        agent_a, agent_b_hn, agent_c_gh, agent_c_rd, return_exceptions=True
    )

    web_hits: list[dict[str, Any]] = []
    if isinstance(res_a, list):
        web_hits.extend(res_a)
    if isinstance(res_hn, list):
        for h in res_hn:
            u = (h.get("urls") or [h["tweet_url"]])[0]
            web_hits.append(
                {
                    "source": "Agent B (HN)",
                    "title": h["text"].replace("[Hacker News] ", "")[:100],
                    "url": u,
                    "domain": urlparse(u).netloc.lstrip("www.") or "news.ycombinator.com",
                    "snippet": f"Hacker News ({h.get('likes', 0)} pts) — {h['text'][:160]}",
                }
            )
    if isinstance(res_gh, list):
        for g in res_gh:
            web_hits.append(
                {
                    "source": "Agent C (GitHub)",
                    "title": g["text"][:100],
                    "url": g["tweet_url"],
                    "domain": "github.com",
                    "snippet": g["text"][:180],
                }
            )
    if isinstance(res_rd, list):
        q_low = query.lower().split()
        for r_item in res_rd:
            if any(w in r_item["text"].lower() for w in q_low if len(w) > 3):
                web_hits.append(
                    {
                        "source": "Agent C (Reddit)",
                        "title": r_item["text"].splitlines()[0][:100],
                        "url": r_item["tweet_url"],
                        "domain": "reddit.com",
                        "snippet": r_item["text"][:180],
                    }
                )

    engine_label = "3-Agent Live Swarm (Exa + HN + GitHub/Reddit)" if EXA_API_KEY else "3-Agent Live Swarm (Web + HN + GitHub/Reddit)"

    # Deduplicate by canonical URL & auto-save fresh web discoveries into Neon RAG!
    seen_urls: set[str] = set()
    merged: list[dict[str, Any]] = []
    saved_new = 0
    existing_canon = db.get_existing_canonical_urls(
        [public_harvester.canonicalize_url(w.get("url") or "") or "" for w in web_hits]
    )

    for item in local_hits + web_hits:
        u = item.get("url") or ""
        if not u or u in seen_urls:
            continue
        seen_urls.add(u)
        merged.append(item)

        if save_to_rag and item["source"] != "Your Vault":
            cu = public_harvester.canonicalize_url(u)
            if cu and cu not in existing_canon and saved_new < 4:
                import hashlib

                wid = f"web_{hashlib.sha1(cu.encode('utf-8')).hexdigest()[:12]}"
                try:
                    db.upsert_bookmark(
                        {
                            "tweet_id": wid,
                            "author_handle": item["domain"][:40],
                            "author_name": item["source"],
                            "text": f"{item['title']}\n{item['snippet']}",
                            "tweet_url": u,
                            "urls": [u],
                            "canonical_url": cu,
                            "created_at": datetime.now(timezone.utc),
                            "is_freebie": any(k in (item["title"] + " " + item["snippet"]).lower() for k in ("free", "credit", "deal", "grant", "open source", "promo")),
                            "category": "web_research",
                            "offer_title": item["title"][:90],
                            "offer_summary": item["snippet"][:200],
                            "action_steps": [],
                            "priority": "medium",
                            "status": "none",
                            "source": "web_research",
                            "worthwhile_score": 7,
                            "personal_score": 7.0,
                        }
                    )
                    existing_canon.add(cu)
                    saved_new += 1
                except Exception:
                    pass

        if len(merged) >= limit:
            break

    # Build a synthetic bookmark list so Jarvis (gpt-oss-120b) delivers a 100% human-structured answer
    rag_items = []
    for m in merged[:6]:
        if m.get("raw_row"):
            rag_items.append(m["raw_row"])
        else:
            rag_items.append(
                {
                    "author_handle": m["domain"],
                    "source": m["source"],
                    "status": "live_web",
                    "priority": "high",
                    "live_status": "active",
                    "offer_title": m["title"],
                    "offer_summary": m["snippet"],
                    "text": f"{m['title']} — {m['snippet']}",
                    "tweet_url": m["url"],
                    "action_steps": [],
                    "deadline": None,
                    "top_comments": [],
                    "kg_facts": [],
                }
            )

    briefing = ai_engine.rag_answer(
        query,
        rag_items,
        graph_summary=graph_analyzer.get_cached_summary(),
        profile_summary=db.get_user_profile_summary(),
    )

    return {
        "engine": engine_label,
        "saved_to_rag": saved_new,
        "briefing": briefing,
        "results": merged,
    }
