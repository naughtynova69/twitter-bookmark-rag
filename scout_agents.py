from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

import ai_engine
import browser_inspector
import db
import sync_bookmarks
from config import settings

# 5 Specialized 24/7 Cloud Web Agents:
# Combines gentle, circuit-breaker-protected X search WITH zero-ban-risk public APIs (HN, GitHub, Reddit).
AGENTS: dict[str, dict[str, Any]] = {
    "ai": {
        "id": "agent_ai",
        "name": "AI & Frontier Models",
        "emoji": "🤖",
        "verify_pages": True,
        "alert_threshold": 8,
        "x_queries": [
            '("free credits" OR "free API" OR "free tier" OR "AI羊毛") (LLM OR AI OR GPU OR Gemini OR Claude OR DeepSeek) -crypto -airdrop min_faves:15 lang:en',
            '("free pro" OR "free trial" OR "promo code" OR "no credit card") (AI OR IDE OR Cursor OR coding OR API) -crypto min_faves:15',
            '(open source OR "open weights" OR github.com) ("AI agent" OR MCP OR "local LLM" OR inference) min_faves:45 lang:en',
            '("free GPU" OR "free compute" OR "free credits") (Modal OR Groq OR Fireworks OR Together OR HuggingFace) min_faves:12',
        ],
        "hn_query": "free AI API credits OR open source LLM",
        "gh_query": "topic:llm OR topic:mcp OR topic:ai-agent stars:>200",
        "subreddits": ["LocalLLaMA", "MachineLearning"],
    },
    "cloud": {
        "id": "agent_cloud",
        "name": "VPS, Cloud & Hosting Deals",
        "emoji": "☁️",
        "verify_pages": True,
        "alert_threshold": 8,
        "x_queries": [
            '("free VPS" OR "cheap VPS" OR "VPS deal" OR "always free") (Linux OR server OR cloud OR ARM OR Hetzner OR RackNerd) -crypto min_faves:8 lang:en',
            '("free credits" OR "startup credits" OR "student pack") (AWS OR GCP OR Azure OR Cloudflare OR Vercel OR Neon) min_faves:12 lang:en',
            '("free tier" OR "free hosting" OR "free domain" OR "self-host") (Docker OR Postgres OR Coolify OR Dokploy) min_faves:15 lang:en',
        ],
        "hn_query": "free VPS OR self-hosted cloud free tier",
        "gh_query": "topic:self-hosted OR topic:docker stars:>300",
        "subreddits": ["selfhosted", "homelab"],
    },
    "vpn": {
        "id": "agent_vpn",
        "name": "VPN, Privacy & Network Deals",
        "emoji": "🛡",
        "verify_pages": True,
        "alert_threshold": 8,
        "x_queries": [
            '("free VPN" OR "VPN deal" OR "cheap VPN" OR "promo code") (Proton OR Mullvad OR Windscribe OR WireGuard) -crypto -airdrop min_faves:8 lang:en',
            '("self-hosted VPN" OR Tailscale OR Headscale OR WireGuard OR "Cloudflare WARP") (free OR guide OR github.com) min_faves:15 lang:en',
            '(Windscribe OR ProtonVPN OR Mullvad OR AdGuard) (free OR promo OR voucher OR deal) min_faves:8 lang:en',
        ],
        "hn_query": "WireGuard OR Tailscale OR VPN open source",
        "gh_query": "topic:wireguard OR topic:vpn OR topic:privacy stars:>200",
        "subreddits": ["VPN", "privacy"],
    },
    "hw": {
        "id": "agent_hw",
        "name": "Hardware, IoT & Embedded",
        "emoji": "🔧",
        "verify_pages": True,
        "alert_threshold": 8,
        "x_queries": [
            '(ESP32 OR "Raspberry Pi" OR STM32 OR "RISC-V" OR FPGA) (open source OR github.com OR free OR deal) min_faves:15 lang:en',
            '("robotics" OR "humanoid" OR "LiDAR" OR "PCB" OR "firmware") (open source OR github.com OR CAD) min_faves:25 lang:en',
            '("dev kit" OR "free hardware" OR "giveaway" OR "deal") (Raspberry Pi OR ESP32 OR GPU OR Jetson OR IoT) -crypto min_faves:10 lang:en',
        ],
        "hn_query": "ESP32 OR RISC-V OR FPGA OR robotics open source",
        "gh_query": "topic:esp32 OR topic:embedded OR topic:robotics stars:>150",
        "subreddits": ["esp32", "embedded"],
    },
    "learn": {
        "id": "agent_learn",
        "name": "SWE, Systems & Learning",
        "emoji": "📚",
        "verify_pages": True,
        "alert_threshold": 8,
        "x_queries": [
            '("free course" OR "full course" OR "free book" OR "open course") (MIT OR Stanford OR CMU OR "machine learning" OR "systems") min_faves:35 lang:en',
            '("research fellowship" OR "funded internship" OR "summer research" OR "grant") (AI OR CS OR engineering) min_faves:20 lang:en',
            '("distributed systems" OR "compiler" OR "operating system" OR "database internals") (github.com OR free OR guide) min_faves:35 lang:en',
        ],
        "hn_query": "free course OR systems engineering book OR fellowship",
        "gh_query": "topic:awesome OR topic:computer-science OR topic:free-programming-books stars:>500",
        "subreddits": ["learnprogramming", "eFreebies"],
    },
}

SPAM_TERMS = (
    "airdrop", "memecoin", "solana", "presale", "whitelist spot", "drop your wallet",
    "follow + rt + tag", "onlyfans", "casino", "betting", "forex signal", "dm me to buy",
    "free followers", "sugar daddy", "cashapp",
)

# Circuit breaker: if X signals rate limit / lock, stop all X calls immediately for this run
_X_CIRCUIT_OPEN = False


def _is_spam(text: str) -> bool:
    low = (text or "").lower()
    return any(term in low for term in SPAM_TERMS)


def _load_scout_x_cookies() -> Path | None:
    """Prefer dedicated SCOUT_COOKIES_JSON (secondary account) to keep main X account 100% isolated."""
    raw_env = os.getenv("SCOUT_COOKIES_JSON", "").strip()
    if raw_env:
        raw = json.loads(raw_env)
        cookie_dict = (
            raw
            if isinstance(raw, dict)
            else {i["name"]: i["value"] for i in raw if isinstance(i, dict) and "name" in i and "value" in i}
        )
        tmp = Path(tempfile.gettempdir()) / "tw_scout_cookies.json"
        tmp.write_text(json.dumps(cookie_dict), encoding="utf-8")
        return tmp
    try:
        return sync_bookmarks._normalize_cookies_source()
    except Exception:
        return None


async def _fetch_x_gentle(client: Any, query: str, count: int = 10) -> list[dict[str, Any]]:
    """Ultra-gentle single-query X search with polite jitter and automatic 429/403 circuit breaker."""
    global _X_CIRCUIT_OPEN
    if _X_CIRCUIT_OPEN or client is None:
        return []
    out: list[dict[str, Any]] = []
    try:
        # Human-like polite spacing (6-10s jitter) so X never sees bot bursts
        await asyncio.sleep(random.uniform(6.0, 10.0))
        results = await client.search_tweet(query, product="Top", count=count)
        for t in results or []:
            tid = str(getattr(t, "id", ""))
            if not tid:
                continue
            d = sync_bookmarks._extract_tweet_dict(t)
            if _is_spam(d["text"]):
                continue
            d["likes"] = int(getattr(t, "favorite_count", 0) or 0)
            out.append(d)
    except Exception as exc:
        msg = str(exc).lower()
        if any(code in msg for code in ("429", "403", "401", "rate limit", "locked", "challenge", "suspended")):
            _X_CIRCUIT_OPEN = True
            print(f"[scout] X circuit breaker TRIPPED (protecting account): {exc}", file=sys.stderr)
        else:
            print(f"[scout] X search skipped: {exc}", file=sys.stderr)
    return out


async def _fetch_hn_candidates(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Zero-ban-risk official Hacker News Algolia API."""
    items: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=10.0) as hc:
            r = await hc.get(
                "https://hn.algolia.com/api/v1/search_by_date",
                params={"query": query, "tags": "story", "hitsPerPage": limit},
            )
            if r.status_code != 200:
                return items
            for hit in r.json().get("hits") or []:
                oid = str(hit.get("objectID") or "")
                title = (hit.get("title") or "").strip()
                url = hit.get("url") or f"https://news.ycombinator.com/item?id={oid}"
                if not oid or not title or _is_spam(title):
                    continue
                items.append(
                    {
                        "tweet_id": f"hn_{oid}",
                        "author_handle": hit.get("author") or "hackernews",
                        "author_name": "Hacker News",
                        "text": f"[Hacker News] {title} ({hit.get('points', 0)} pts)",
                        "tweet_url": f"https://news.ycombinator.com/item?id={oid}",
                        "urls": [url],
                        "created_at": datetime.now(timezone.utc),
                        "likes": int(hit.get("points") or 0),
                    }
                )
    except Exception:
        pass
    return items


async def _fetch_reddit_candidates(subreddits: list[str], limit: int = 4) -> list[dict[str, Any]]:
    """Zero-ban-risk public Reddit JSON feed."""
    items: list[dict[str, Any]] = []
    headers = {"User-Agent": "VijayBookmarkRAG/2.0 (personal non-commercial reader)"}
    try:
        async with httpx.AsyncClient(timeout=10.0, headers=headers) as hc:
            for sub in subreddits[:2]:
                r = await hc.get(f"https://www.reddit.com/r/{sub}/hot.json", params={"limit": limit})
                if r.status_code != 200:
                    continue
                for child in (r.json().get("data") or {}).get("children") or []:
                    d = child.get("data") or {}
                    rid = str(d.get("id") or "")
                    title = (d.get("title") or "").strip()
                    if not rid or not title or d.get("stickied") or _is_spam(title):
                        continue
                    selftext = (d.get("selftext") or "").strip()[:260]
                    link = d.get("url") or f"https://www.reddit.com{d.get('permalink', '')}"
                    items.append(
                        {
                            "tweet_id": f"rd_{rid}",
                            "author_handle": f"r/{sub}",
                            "author_name": f"Reddit r/{sub}",
                            "text": f"[r/{sub}] {title}\n{selftext}".strip(),
                            "tweet_url": f"https://www.reddit.com{d.get('permalink', '')}",
                            "urls": [link],
                            "created_at": datetime.now(timezone.utc),
                            "likes": int(d.get("ups") or 0),
                        }
                    )
    except Exception:
        pass
    return items


async def run_one_agent(client: Any, key: str, slot_index: int, min_score: int = 7, notify: bool = True) -> dict[str, int]:
    cfg = AGENTS[key]
    agent_id = cfg["id"]
    x_query = cfg["x_queries"][slot_index % len(cfg["x_queries"])]

    try:
        # Run zero-ban-risk public feeds concurrently + 1 ultra-gentle X query
        hn_task = _fetch_hn_candidates(cfg["hn_query"], limit=4)
        rd_task = _fetch_reddit_candidates(cfg["subreddits"], limit=3)
        x_task = _fetch_x_gentle(client, x_query, count=10)
        hn_items, rd_items, x_items = await asyncio.gather(hn_task, rd_task, x_task)

        by_id: dict[str, dict[str, Any]] = {}
        for item in x_items + hn_items + rd_items:
            by_id[item["tweet_id"]] = item
        candidates = list(by_id.values())

        if not candidates:
            db.record_agent_run(agent_id, cfg["name"], cfg["emoji"], status="ok", scanned=0, kept=0, notified=0, schedule_label="Every 3h (Safe Mode)")
            return {"scanned": 0, "kept": 0, "notified": 0}

        existing = db.get_existing_tweet_ids([c["tweet_id"] for c in candidates])
        fresh = [c for c in candidates if c["tweet_id"] not in existing]
        if not fresh:
            db.record_agent_run(agent_id, cfg["name"], cfg["emoji"], status="ok", scanned=len(candidates), kept=0, notified=0, schedule_label="Every 3h (Safe Mode)")
            return {"scanned": len(candidates), "kept": 0, "notified": 0}

        scored = ai_engine.score_scout_batch(fresh, agent_role=key)
        kept_records: list[dict[str, Any]] = []

        for t in fresh:
            s = scored[t["tweet_id"]]
            if s.get("worthwhile_score", 0) < min_score:
                continue
            embed_input = f"{s['offer_title']}\n{s['offer_summary']}\n{t['text']}"
            embedding = ai_engine.embed_text(embed_input)
            rec = {
                **t,
                **s,
                "source": agent_id,
                "embedding": embedding,
                "notified": False,
            }
            db.upsert_bookmark(rec)
            kept_records.append(rec)

        if cfg["verify_pages"] and kept_records and settings.VERIFY_OFFER_PAGES:
            sem = asyncio.Semaphore(4)

            async def _verify(rec: dict[str, Any]) -> None:
                async with sem:
                    verified = await browser_inspector.verify_bookmark_offer(rec)
                    if verified:
                        rec["live_status"] = verified["live_status"]
                        rec["status"] = verified["status"]
                        if verified.get("deadline"):
                            rec["deadline"] = verified["deadline"]

            await asyncio.gather(*(_verify(r) for r in kept_records))

        notified = 0
        for rec in kept_records:
            if rec.get("live_status") == "expired":
                continue
            if notify and rec.get("worthwhile_score", 0) >= cfg["alert_threshold"]:
                if rec.get("is_freebie"):
                    ok = await sync_bookmarks.send_telegram_alert(rec)
                else:
                    tweet_snip = (rec.get("text") or "").strip()[:420]
                    ext_links = [u for u in (rec.get("urls") or []) if "x.com" not in u and "twitter.com" not in u][:2]
                    links_line = ("\n🔗 Links: " + " | ".join(ext_links)) if ext_links else ""
                    ok = await sync_bookmarks.send_telegram_text(
                        f"{cfg['emoji']} {cfg['name']} [{rec['worthwhile_score']}/10]\n\n"
                        f"{rec['offer_title']}\n"
                        f"📝 @{rec.get('author_handle','?')}:\n{tweet_snip}{links_line}\n\n"
                        f"Takeaway: {rec['offer_summary']}\n"
                        f"🔗 {rec['tweet_url']}"
                    )
                if ok:
                    db.mark_notified([rec["tweet_id"]])
                    notified += 1

        db.record_agent_run(
            agent_id,
            cfg["name"],
            cfg["emoji"],
            status="ok",
            scanned=len(candidates),
            kept=len(kept_records),
            notified=notified,
            schedule_label="Every 3h (Safe Mode)",
        )
        return {"scanned": len(candidates), "kept": len(kept_records), "notified": notified}
    except Exception as exc:
        db.record_agent_run(
            agent_id,
            cfg["name"],
            cfg["emoji"],
            status="error",
            last_error=str(exc)[:200],
            schedule_label="Every 3h (Safe Mode)",
        )
        print(f"[{agent_id}] ERROR: {exc}", file=sys.stderr)
        return {"scanned": 0, "kept": 0, "notified": 0}


async def run_scouts(agent_choice: str = "all", notify: bool = True) -> dict[str, dict[str, int]]:
    client = None
    cookie_file = _load_scout_x_cookies()
    if cookie_file:
        try:
            from twikit import Client

            client = Client("en-US")
            client.load_cookies(str(cookie_file))
        except Exception:
            client = None

    slot_idx = (datetime.now(timezone.utc).hour // 3)
    keys = list(AGENTS.keys()) if agent_choice == "all" else [agent_choice]
    out: dict[str, dict[str, int]] = {}
    for k in keys:
        if k in AGENTS:
            out[AGENTS[k]["id"]] = await run_one_agent(client, k, slot_idx, min_score=7, notify=notify)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 5 Account-Safe 24/7 Cloud Discovery Agents")
    parser.add_argument("--agent", choices=["all", "ai", "cloud", "vpn", "hw", "learn"], default="all")
    parser.add_argument("--no-notify", action="store_true")
    args = parser.parse_args()

    res = asyncio.run(run_scouts(agent_choice=args.agent, notify=not args.no_notify))
    for name, stats in res.items():
        print(f"[{name}] scanned={stats['scanned']} kept={stats['kept']} notified={stats['notified']}")


if __name__ == "__main__":
    main()
