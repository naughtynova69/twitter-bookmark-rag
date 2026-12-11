from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

import ai_engine
import browser_inspector
import db
import evolution_engine
import public_harvester
import self_architect
import sync_bookmarks
from config import settings

# 5 Specialized 24/7 Cloud Web Agents:
# Combines Top 5 Zero-Login/Zero-CAPTCHA Public Sources (HN, GitHub, Reddit, Dev.to, LowEndBox RSS)
# + Bandit-evolved gentle X search (with 429/403 circuit breaker) + cross-source URL deduplication.
AGENTS: dict[str, dict[str, Any]] = {
    "ai": {
        "id": "agent_ai",
        "name": "AI & Frontier Models",
        "emoji": "🤖",
        "verify_pages": True,
        "alert_threshold": 8,
        "hn_query": "free AI API credits OR open source LLM",
        "gh_query": "topic:llm OR topic:mcp OR topic:ai-agent stars:>200",
        "subreddits": ["LocalLLaMA", "MachineLearning"],
        "devto_tag": "ai",
    },
    "cloud": {
        "id": "agent_cloud",
        "name": "VPS, Cloud & Hosting Deals",
        "emoji": "☁️",
        "verify_pages": True,
        "alert_threshold": 8,
        "hn_query": "free VPS OR self-hosted cloud free tier",
        "gh_query": "topic:self-hosted OR topic:docker stars:>300",
        "subreddits": ["selfhosted", "homelab"],
        "rss_url": "https://lowendbox.com/feed/",
        "rss_name": "lowendbox",
    },
    "vpn": {
        "id": "agent_vpn",
        "name": "VPN, Privacy & Network Deals",
        "emoji": "🛡",
        "verify_pages": True,
        "alert_threshold": 8,
        "hn_query": "WireGuard OR Tailscale OR VPN open source",
        "gh_query": "topic:wireguard OR topic:vpn OR topic:privacy stars:>200",
        "subreddits": ["VPN", "privacy"],
        "devto_tag": "security",
    },
    "hw": {
        "id": "agent_hw",
        "name": "Hardware, IoT & Embedded",
        "emoji": "🔧",
        "verify_pages": True,
        "alert_threshold": 8,
        "hn_query": "ESP32 OR RISC-V OR FPGA OR robotics open source",
        "gh_query": "topic:esp32 OR topic:embedded OR topic:robotics stars:>150",
        "subreddits": ["esp32", "embedded"],
        "devto_tag": "iot",
    },
    "learn": {
        "id": "agent_learn",
        "name": "SWE, Systems & Learning",
        "emoji": "📚",
        "verify_pages": True,
        "alert_threshold": 8,
        "hn_query": "free course OR systems engineering book OR fellowship",
        "gh_query": "topic:computer-science OR topic:free-programming-books stars:>500",
        "subreddits": ["learnprogramming", "eFreebies"],
        "devto_tag": "opensource",
    },
    "grants": {
        "id": "agent_grants",
        "name": "Hackathons & Research Grants",
        "emoji": "🏆",
        "verify_pages": True,
        "alert_threshold": 8,
        "hn_query": "AI hackathon free credits OR research compute grant",
        "gh_query": "topic:hackathon OR topic:research-grant stars:>50",
        "subreddits": ["MachineLearning", "hackathons"],
        "devto_tag": "hackathon",
    },
}

_X_CIRCUIT_OPEN = False
MAX_INSTANT_ALERTS_PER_SWEEP = 3  # Anti-spam cap: never flood Vijay's Telegram


def _load_scout_x_cookies() -> Path | None:
    """Prefer dedicated SCOUT_COOKIES_JSON (secondary X account) to keep main account isolated."""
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
    global _X_CIRCUIT_OPEN
    if _X_CIRCUIT_OPEN or client is None or not query:
        return []
    out: list[dict[str, Any]] = []
    try:
        from datetime import datetime, timedelta, timezone

        await asyncio.sleep(random.uniform(6.0, 10.0))
        since_date = (datetime.now(timezone.utc) - timedelta(hours=24)).strftime("%Y-%m-%d")
        fresh_query = f"{query} since:{since_date}" if "since:" not in query else query
        results = await client.search_tweet(fresh_query, product="Latest", count=count)
        for t in results or []:
            tid = str(getattr(t, "id", ""))
            if not tid:
                continue
            d = sync_bookmarks._extract_tweet_dict(t)
            if public_harvester.is_spam(d["text"]):
                continue
            ext = browser_inspector.pick_offer_url(d.get("urls") or [])
            d["canonical_url"] = public_harvester.canonicalize_url(ext) if ext else None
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


async def run_one_agent(
    client: Any,
    key: str,
    min_score: int = 7,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    cfg = AGENTS[key]
    agent_id = cfg["id"]
    tuning = self_architect.get_tuning()
    strategy = evolution_engine.pick_strategy(key, source_type="x", epsilon=float(tuning["explore_epsilon"]))
    min_score = int(tuning["min_score"])
    x_query = strategy["query"] if strategy else ""
    strategy_id = strategy["id"] if strategy else None

    try:
        pub_items, x_items = await asyncio.gather(
            public_harvester.harvest_public_sources(cfg),
            _fetch_x_gentle(client, x_query, count=10),
        )

        # Deduplicate within batch by tweet_id AND canonical_url
        by_id: dict[str, dict[str, Any]] = {}
        seen_urls: set[str] = set()
        for item in x_items + pub_items:
            cu = item.get("canonical_url")
            if cu and cu in seen_urls:
                continue
            if cu:
                seen_urls.add(cu)
            by_id[item["tweet_id"]] = item
        candidates = list(by_id.values())

        if not candidates:
            evolution_engine.record_strategy_outcome(strategy_id, kept=0)
            db.record_agent_run(agent_id, cfg["name"], cfg["emoji"], status="ok", scanned=0, kept=0, notified=0, schedule_label="Every 3h (Safe+Public)")
            return {"scanned": 0, "kept": 0, "notified": 0}, []

        existing_ids = db.get_existing_tweet_ids([c["tweet_id"] for c in candidates])
        existing_urls = db.get_existing_canonical_urls([c.get("canonical_url") or "" for c in candidates])
        fresh = [
            c for c in candidates
            if c["tweet_id"] not in existing_ids
            and (not c.get("canonical_url") or c["canonical_url"] not in existing_urls)
        ]

        if not fresh:
            evolution_engine.record_strategy_outcome(strategy_id, kept=0)
            db.record_agent_run(agent_id, cfg["name"], cfg["emoji"], status="ok", scanned=len(candidates), kept=0, notified=0, schedule_label="Every 3h (Safe+Public)")
            return {"scanned": len(candidates), "kept": 0, "notified": 0}, []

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
                "_agent_cfg": cfg,
            }
            db.upsert_bookmark(rec)
            kept_records.append(rec)

        live_count = 0
        if cfg["verify_pages"] and kept_records and settings.VERIFY_OFFER_PAGES:
            sem = asyncio.Semaphore(4)

            async def _verify(rec: dict[str, Any]) -> None:
                nonlocal live_count
                async with sem:
                    verified = await browser_inspector.verify_bookmark_offer(rec)
                    if verified:
                        rec["live_status"] = verified["live_status"]
                        rec["status"] = verified["status"]
                        if verified["live_status"] == "active":
                            live_count += 1
                        if verified.get("deadline"):
                            rec["deadline"] = verified["deadline"]

            await asyncio.gather(*(_verify(r) for r in kept_records))

        evolution_engine.record_strategy_outcome(strategy_id, kept=len(kept_records), live_verified=live_count)
        db.record_agent_run(
            agent_id,
            cfg["name"],
            cfg["emoji"],
            status="ok",
            scanned=len(candidates),
            kept=len(kept_records),
            notified=0,
            schedule_label="Every 3h (Safe+Public)",
        )
        alert_candidates = [
            r for r in kept_records
            if r.get("live_status") != "expired" and r.get("worthwhile_score", 0) >= cfg["alert_threshold"]
        ]
        return {"scanned": len(candidates), "kept": len(kept_records), "notified": 0}, alert_candidates
    except Exception as exc:
        db.record_agent_run(
            agent_id,
            cfg["name"],
            cfg["emoji"],
            status="error",
            last_error=str(exc)[:200],
            schedule_label="Every 3h (Safe+Public)",
        )
        print(f"[{agent_id}] ERROR: {exc}", file=sys.stderr)
        return {"scanned": 0, "kept": 0, "notified": 0}, []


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

    keys = list(AGENTS.keys()) if agent_choice == "all" else [agent_choice]
    out: dict[str, dict[str, int]] = {}
    all_alerts: list[dict[str, Any]] = []

    for k in keys:
        if k in AGENTS:
            stats, candidates = await run_one_agent(client, k, min_score=7)
            out[AGENTS[k]["id"]] = stats
            all_alerts.extend(candidates)

    # Smart Alert Cap: send only top MAX_INSTANT_ALERTS_PER_SWEEP gems to Telegram (zero spam!)
    if notify and all_alerts:
        all_alerts.sort(
            key=lambda r: (
                r.get("live_status") == "active",
                r.get("worthwhile_score", 0),
                r.get("likes", 0),
            ),
            reverse=True,
        )
        for rec in all_alerts[:MAX_INSTANT_ALERTS_PER_SWEEP]:
            cfg = rec.get("_agent_cfg") or {"emoji": "🎯", "name": "Cloud Agent"}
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
                out[rec["source"]]["notified"] += 1

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 5 Self-Improving Multi-Source Cloud Agents")
    parser.add_argument("--agent", choices=["all", "ai", "cloud", "vpn", "hw", "learn", "grants"], default="all")
    parser.add_argument("--no-notify", action="store_true")
    args = parser.parse_args()

    res = asyncio.run(run_scouts(agent_choice=args.agent, notify=not args.no_notify))
    for name, stats in res.items():
        print(f"[{name}] scanned={stats['scanned']} kept={stats['kept']} notified={stats['notified']}")


if __name__ == "__main__":
    main()
