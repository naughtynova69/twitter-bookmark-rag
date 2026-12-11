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


# ---------------------------------------------------------------------------
# MODE 2: AI Prompt / Exa-Style Neural RAG Search (Neon RRF + KG + Graphify)
# ---------------------------------------------------------------------------
def ai_prompt_search(question: str, only_bookmarks: bool = False) -> tuple[str, list[dict[str, Any]]]:
    expanded = ai_engine.expand_search_query(question)
    q_vec = ai_engine.embed_text(question)

    seen: dict[str, dict[str, Any]] = {}
    for q_str in (question, expanded["keywords"]):
        if not q_str:
            continue
        for row in db.search_bookmarks(q_str, q_vec, limit=6, only_bookmarks=only_bookmarks):
            tid = row["tweet_id"]
            if tid not in seen or float(row.get("score") or 0) > float(seen[tid].get("score") or 0):
                seen[tid] = row

    matches = sorted(
        seen.values(),
        key=lambda r: (float(r.get("score") or 0), float(r.get("personal_score") or 0)),
        reverse=True,
    )[:5]
    g_sum = graph_analyzer.get_cached_summary()
    p_sum = db.get_user_profile_summary()
    scope_note = " (Searching ONLY Vijay's own X bookmarks)" if only_bookmarks else ""
    answer = ai_engine.rag_answer(question + scope_note, matches, graph_summary=g_sum, profile_summary=p_sum)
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


async def google_style_search(query: str, limit: int = 8) -> dict[str, Any]:
    """
    Google-like ranked index combining:
      1) Your personal Neon Bookmark/Scout index (top 3 exact hits)
      2) Live Web (Exa Neural API if EXA_API_KEY is set, else $0 DuckDuckGo + HN + GitHub)
    """
    local_rows = db.search_bookmarks(query, None, limit=3)
    local_hits = [
        {
            "source": "Your DB",
            "title": (r.get("offer_title") or r["text"][:70]).strip(),
            "url": r["tweet_url"],
            "domain": "x.com (Saved)",
            "snippet": (r.get("offer_summary") or r["text"])[:160],
        }
        for r in local_rows
    ]

    if EXA_API_KEY:
        web_hits = await _exa_web_search(query, limit=6)
        engine_label = "Exa Neural Search + Your Neon Index"
    else:
        ddg_task = _ddg_web_search(query, limit=4)
        hn_task = public_harvester.fetch_hn(query, limit=3)
        gh_task = public_harvester.fetch_github(query, limit=2)
        ddg_res, hn_res, gh_res = await asyncio.gather(ddg_task, hn_task, gh_task, return_exceptions=True)

        web_hits = []
        if isinstance(ddg_res, list):
            web_hits.extend(ddg_res)
        if isinstance(hn_res, list):
            for h in hn_res:
                u = (h.get("urls") or [h["tweet_url"]])[0]
                web_hits.append(
                    {
                        "source": "HN",
                        "title": h["text"].replace("[Hacker News] ", "")[:100],
                        "url": u,
                        "domain": urlparse(u).netloc.lstrip("www.") or "news.ycombinator.com",
                        "snippet": f"Hacker News discussion ({h.get('likes', 0)} pts)",
                    }
                )
        if isinstance(gh_res, list):
            for g in gh_res:
                web_hits.append(
                    {
                        "source": "GitHub",
                        "title": g["text"][:100],
                        "url": g["tweet_url"],
                        "domain": "github.com",
                        "snippet": g["text"][:170],
                    }
                )
        engine_label = "Open Meta-Search (DDG + HN + GitHub) + Your Neon Index"

    # Deduplicate by URL
    seen_urls: set[str] = set()
    merged: list[dict[str, str]] = []
    for item in local_hits + web_hits:
        u = item.get("url") or ""
        if not u or u in seen_urls:
            continue
        seen_urls.add(u)
        merged.append(item)
        if len(merged) >= limit:
            break

    return {"engine": engine_label, "results": merged}
