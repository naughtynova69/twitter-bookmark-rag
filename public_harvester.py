from __future__ import annotations

import asyncio
import hashlib
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

SPAM_TERMS = (
    "airdrop", "memecoin", "solana", "presale", "whitelist spot", "drop your wallet",
    "follow + rt + tag", "onlyfans", "casino", "betting", "forex signal", "dm me to buy",
    "free followers", "sugar daddy", "cashapp",
)

HEADERS = {"User-Agent": "VijayJarvisHarvester/3.0 (personal non-commercial open-web aggregator)"}


def canonicalize_url(url: str) -> str | None:
    """Normalize URL (strip tracking params, trailing slashes, www.) for cross-source deduplication."""
    if not url:
        return None
    try:
        p = urlsplit(url.strip())
        host = p.netloc.lower().lstrip("www.")
        if not host or host in ("x.com", "twitter.com", "t.co"):
            return None
        path = p.path.rstrip("/") or "/"
        return urlunsplit((p.scheme.lower() or "https", host, path, "", ""))
    except Exception:
        return None


def is_spam(text: str) -> bool:
    low = (text or "").lower()
    return any(term in low for term in SPAM_TERMS)


async def fetch_hn(query: str, limit: int = 5, since_hours: int | None = None) -> list[dict[str, Any]]:
    """Source 1: Official Hacker News Algolia API ($0, zero login, zero CAPTCHA)."""
    items: list[dict[str, Any]] = []
    try:
        params: dict[str, Any] = {"query": query, "tags": "story", "hitsPerPage": limit}
        if since_hours:
            cutoff = int((datetime.now(timezone.utc) - timedelta(hours=since_hours)).timestamp())
            params["numericFilters"] = f"created_at_i>{cutoff}"
        async with httpx.AsyncClient(timeout=10.0, headers=HEADERS) as hc:
            r = await hc.get("https://hn.algolia.com/api/v1/search_by_date", params=params)
            if r.status_code != 200:
                return items
            for hit in r.json().get("hits") or []:
                oid = str(hit.get("objectID") or "")
                title = (hit.get("title") or "").strip()
                url = hit.get("url") or f"https://news.ycombinator.com/item?id={oid}"
                if not oid or not title or is_spam(title):
                    continue
                created_ts = (
                    datetime.fromtimestamp(int(hit["created_at_i"]), tz=timezone.utc)
                    if hit.get("created_at_i")
                    else datetime.now(timezone.utc)
                )
                items.append(
                    {
                        "tweet_id": f"hn_{oid}",
                        "author_handle": hit.get("author") or "hackernews",
                        "author_name": "Hacker News",
                        "text": f"[Hacker News] {title} ({hit.get('points', 0)} pts)",
                        "tweet_url": f"https://news.ycombinator.com/item?id={oid}",
                        "urls": [url],
                        "canonical_url": canonicalize_url(url),
                        "created_at": created_ts,
                        "likes": int(hit.get("points") or 0),
                    }
                )
    except Exception:
        pass
    return items


async def fetch_github(query: str, limit: int = 4) -> list[dict[str, Any]]:
    """Source 2: Official GitHub Search API ($0, trending open-source repos pushed in last 14 days)."""
    items: list[dict[str, Any]] = []
    since = (datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%d")
    try:
        async with httpx.AsyncClient(timeout=10.0, headers={**HEADERS, "Accept": "application/vnd.github+json"}) as hc:
            r = await hc.get(
                "https://api.github.com/search/repositories",
                params={"q": f"{query} pushed:>{since}", "sort": "stars", "order": "desc", "per_page": limit},
            )
            if r.status_code != 200:
                return items
            for repo in r.json().get("items") or []:
                rid = str(repo.get("id") or "")
                full_name = repo.get("full_name") or ""
                desc = (repo.get("description") or "").strip()
                url = repo.get("html_url") or ""
                stars = int(repo.get("stargazers_count") or 0)
                if not rid or not full_name or is_spam(desc):
                    continue
                raw_dt = repo.get("pushed_at") or repo.get("created_at") or ""
                try:
                    created_ts = datetime.fromisoformat(raw_dt.replace("Z", "+00:00"))
                except Exception:
                    created_ts = datetime.now(timezone.utc)
                items.append(
                    {
                        "tweet_id": f"gh_{rid}",
                        "author_handle": (repo.get("owner") or {}).get("login") or "github",
                        "author_name": "GitHub",
                        "text": f"[GitHub ⭐{stars}] {full_name}: {desc}",
                        "tweet_url": url,
                        "urls": [url] + ([repo["homepage"]] if repo.get("homepage") else []),
                        "canonical_url": canonicalize_url(url),
                        "created_at": created_ts,
                        "likes": stars,
                    }
                )
    except Exception:
        pass
    return items


async def fetch_reddit(subreddits: list[str], limit: int = 4) -> list[dict[str, Any]]:
    """Source 3: Public Reddit JSON ($0, zero login, zero CAPTCHA)."""
    items: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=10.0, headers=HEADERS) as hc:
            for sub in subreddits[:2]:
                r = await hc.get(f"https://www.reddit.com/r/{sub}/hot.json", params={"limit": limit})
                if r.status_code != 200:
                    continue
                for child in (r.json().get("data") or {}).get("children") or []:
                    d = child.get("data") or {}
                    rid = str(d.get("id") or "")
                    title = (d.get("title") or "").strip()
                    if not rid or not title or d.get("stickied") or is_spam(title):
                        continue
                    selftext = (d.get("selftext") or "").strip()[:260]
                    link = d.get("url") or f"https://www.reddit.com{d.get('permalink', '')}"
                    created_ts = (
                        datetime.fromtimestamp(float(d["created_utc"]), tz=timezone.utc)
                        if d.get("created_utc")
                        else datetime.now(timezone.utc)
                    )
                    items.append(
                        {
                            "tweet_id": f"rd_{rid}",
                            "author_handle": f"r/{sub}",
                            "author_name": f"Reddit r/{sub}",
                            "text": f"[r/{sub}] {title}\n{selftext}".strip(),
                            "tweet_url": f"https://www.reddit.com{d.get('permalink', '')}",
                            "urls": [link],
                            "canonical_url": canonicalize_url(link),
                            "created_at": created_ts,
                            "likes": int(d.get("ups") or 0),
                        }
                    )
    except Exception:
        pass
    return items


async def fetch_devto(tag: str, limit: int = 3) -> list[dict[str, Any]]:
    """Source 4: Official Dev.to Public API ($0, zero login — great for free dev tools, courses, SWE guides)."""
    items: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=10.0, headers=HEADERS) as hc:
            r = await hc.get(
                "https://dev.to/api/articles",
                params={"tag": tag, "top": 7, "per_page": limit},
            )
            if r.status_code != 200:
                return items
            for art in r.json() or []:
                aid = str(art.get("id") or "")
                title = (art.get("title") or "").strip()
                desc = (art.get("description") or "").strip()
                url = art.get("url") or ""
                if not aid or not title or is_spam(title):
                    continue
                raw_pub = art.get("published_at") or ""
                try:
                    created_ts = datetime.fromisoformat(raw_pub.replace("Z", "+00:00"))
                except Exception:
                    created_ts = datetime.now(timezone.utc)
                items.append(
                    {
                        "tweet_id": f"dev_{aid}",
                        "author_handle": (art.get("user") or {}).get("username") or "devto",
                        "author_name": "Dev.to",
                        "text": f"[Dev.to] {title} — {desc}",
                        "tweet_url": url,
                        "urls": [url],
                        "canonical_url": canonicalize_url(url),
                        "created_at": created_ts,
                        "likes": int(art.get("positive_reactions_count") or 0),
                    }
                )
    except Exception:
        pass
    return items


async def fetch_rss_deals(feed_url: str, source_prefix: str = "rss", limit: int = 4) -> list[dict[str, Any]]:
    """Source 5: Public RSS Feeds (e.g. LowEndBox for $1-$3 VPS & cheap hosting deals, zero login/CAPTCHA)."""
    items: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=10.0, headers=HEADERS, follow_redirects=True) as hc:
            r = await hc.get(feed_url)
            if r.status_code != 200:
                return items
            root = ET.fromstring(r.text)
            for node in root.findall(".//item")[:limit]:
                title = (node.findtext("title") or "").strip()
                link = (node.findtext("link") or "").strip()
                desc = (node.findtext("description") or "").strip()[:260]
                if not title or not link or is_spam(title):
                    continue
                hid = hashlib.sha1(link.encode("utf-8")).hexdigest()[:12]
                items.append(
                    {
                        "tweet_id": f"{source_prefix}_{hid}",
                        "author_handle": source_prefix,
                        "author_name": source_prefix.upper(),
                        "text": f"[{source_prefix.upper()}] {title}\n{desc}".strip(),
                        "tweet_url": link,
                        "urls": [link],
                        "canonical_url": canonicalize_url(link),
                        "created_at": datetime.now(timezone.utc),
                        "likes": 25,
                    }
                )
    except Exception:
        pass
    return items


async def harvest_public_sources(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Concurrently harvest all relevant zero-login public sources for a given agent."""
    tasks = []
    if cfg.get("hn_query"):
        tasks.append(fetch_hn(cfg["hn_query"], limit=4))
    if cfg.get("gh_query"):
        tasks.append(fetch_github(cfg["gh_query"], limit=3))
    if cfg.get("subreddits"):
        tasks.append(fetch_reddit(cfg["subreddits"], limit=3))
    if cfg.get("devto_tag"):
        tasks.append(fetch_devto(cfg["devto_tag"], limit=3))
    if cfg.get("rss_url"):
        tasks.append(fetch_rss_deals(cfg["rss_url"], source_prefix=cfg.get("rss_name", "rss"), limit=4))

    batches = await asyncio.gather(*tasks, return_exceptions=True)
    out: list[dict[str, Any]] = []
    for b in batches:
        if isinstance(b, list):
            out.extend(b)
    return out
