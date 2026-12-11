from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, timezone
from typing import Any

import ai_engine
import browser_inspector
import db
import sync_bookmarks
from config import settings

# 5 Specialized 24/7 Cloud Web Agents covering the breadth of X for Vijay
AGENTS: dict[str, dict[str, Any]] = {
    "ai": {
        "id": "agent_ai",
        "name": "AI & Frontier Models",
        "emoji": "🤖",
        "verify_pages": True,
        "alert_threshold": 8,
        "packs": [
            [
                '("free credits" OR "free API" OR "free tier") (LLM OR AI OR GPU OR inference OR Gemini OR Claude OR DeepSeek) -crypto -airdrop min_faves:15 lang:en',
                '(open source OR "open weights" OR github.com) ("AI agent" OR MCP OR "local LLM" OR reasoning) min_faves:45 lang:en',
            ],
            [
                '("free pro" OR "free trial" OR "promo code" OR "no credit card") (AI OR IDE OR Cursor OR coding OR API) -crypto min_faves:15 lang:en',
                '(release OR benchmark OR "beats") (LLM OR VLM OR multimodal OR quantization OR Triton) github.com min_faves:45 lang:en',
            ],
            [
                '("free GPU" OR "free compute" OR "inference") (Modal OR Groq OR Fireworks OR Together OR HuggingFace OR Kaggle) min_faves:12 lang:en',
                '("open source" OR "just dropped") ("coding agent" OR RAG OR "knowledge graph" OR "voice AI") github.com min_faves:35 lang:en',
            ],
        ],
    },
    "cloud": {
        "id": "agent_cloud",
        "name": "VPS, Cloud & Hosting Deals",
        "emoji": "☁️",
        "verify_pages": True,
        "alert_threshold": 8,
        "packs": [
            [
                '("free VPS" OR "cheap VPS" OR "VPS deal" OR "always free") (Linux OR server OR cloud OR ARM OR Hetzner OR RackNerd) -crypto min_faves:8 lang:en',
                '("free credits" OR "startup credits" OR "student pack") (AWS OR GCP OR Azure OR Cloudflare OR Vercel OR Neon OR DigitalOcean) min_faves:12 lang:en',
            ],
            [
                '("free tier" OR "free hosting" OR "free domain" OR "self-host") (Docker OR Postgres OR Kubernetes OR Coolify OR Dokploy) min_faves:15 lang:en',
                '("promo code" OR "discount" OR "lifetime deal" OR "$1/mo" OR "$2/mo") (VPS OR server OR hosting OR cloud) -crypto min_faves:8 lang:en',
            ],
            [
                '("free database" OR "free serverless" OR "free storage" OR "free bandwidth") (Cloudflare OR Oracle OR Supabase OR Neon OR Fly.io) min_faves:12 lang:en',
                '("github student" OR "developer pack" OR "free for developers") (cloud OR domain OR server OR hosting) min_faves:15 lang:en',
            ],
        ],
    },
    "vpn": {
        "id": "agent_vpn",
        "name": "VPN, Privacy & Network Deals",
        "emoji": "🛡",
        "verify_pages": True,
        "alert_threshold": 8,
        "packs": [
            [
                '("free VPN" OR "VPN deal" OR "cheap VPN" OR "promo code") (Proton OR Mullvad OR Windscribe OR Surfshark OR WireGuard) -crypto -airdrop min_faves:8 lang:en',
                '("self-hosted VPN" OR Tailscale OR Headscale OR WireGuard OR "Cloudflare WARP" OR ZeroTier) (free OR guide OR github.com) min_faves:15 lang:en',
            ],
            [
                '("free proxy" OR "tunnel" OR "reverse proxy" OR "zero trust") (Cloudflare OR Tailscale OR ngrok OR Pangolin OR WireGuard) min_faves:15 lang:en',
                '("privacy" OR "encrypted" OR "VPN" OR "DNS") ("free tier" OR "open source" OR deal OR discount) -crypto min_faves:15 lang:en',
            ],
            [
                '(Windscribe OR ProtonVPN OR Mullvad OR IVPN OR AdGuard) (free OR promo OR voucher OR deal OR GB) min_faves:8 lang:en',
                '("network security" OR "firewall" OR "homelab" OR "VPS VPN") (WireGuard OR Tailscale OR open source) min_faves:15 lang:en',
            ],
        ],
    },
    "hw": {
        "id": "agent_hw",
        "name": "Hardware, IoT & Embedded",
        "emoji": "🔧",
        "verify_pages": True,
        "alert_threshold": 8,
        "packs": [
            [
                '(ESP32 OR "Raspberry Pi" OR STM32 OR Arduino OR "RISC-V" OR FPGA) (open source OR github.com OR free OR deal) min_faves:15 lang:en',
                '("robotics" OR "humanoid" OR "LiDAR" OR "PCB" OR "firmware") (open source OR github.com OR CAD OR build) min_faves:25 lang:en',
            ],
            [
                '("dev kit" OR "free hardware" OR "giveaway" OR "deal") (Raspberry Pi OR ESP32 OR GPU OR Jetson OR microcontroller OR IoT) -crypto min_faves:10 lang:en',
                '("edge AI" OR "embedded" OR "IoT" OR "sensor" OR "RTOS") (github.com OR tutorial OR project) min_faves:20 lang:en',
            ],
            [
                '("homelab" OR "mini PC" OR "SBC" OR "GPU deal" OR "electronics") (deal OR cheap OR open source OR build) min_faves:15 lang:en',
                '("KiCad" OR "Verilog" OR "Rust embedded" OR "MicroPython" OR "Home Assistant") (github.com OR guide OR release) min_faves:18 lang:en',
            ],
        ],
    },
    "learn": {
        "id": "agent_learn",
        "name": "SWE, Systems & Learning",
        "emoji": "📚",
        "verify_pages": True,
        "alert_threshold": 8,
        "packs": [
            [
                '("free course" OR "full course" OR "free book" OR "open course") (MIT OR Stanford OR CMU OR "machine learning" OR "systems" OR "SWE") min_faves:35 lang:en',
                '("research fellowship" OR "funded internship" OR "summer research" OR "scholarship") (AI OR CS OR engineering) min_faves:20 lang:en',
            ],
            [
                '("distributed systems" OR "compiler" OR "operating system" OR "database internals" OR "from scratch") (github.com OR free OR guide) min_faves:35 lang:en',
                '("roadmap" OR "foundations" OR "interactive" OR "visual guide") (AI OR ML OR "computer architecture" OR algorithms) min_faves:40 lang:en',
            ],
            [
                '("open source" OR "free ebook" OR "cheat sheet" OR "handbook") ("software engineering" OR "system design" OR "deep learning" OR Rust) min_faves:35 lang:en',
                '("hackathon" OR "grant" OR "bounty" OR "free certification") (AI OR developer OR open source) -crypto -web3 min_faves:15 lang:en',
            ],
        ],
    },
}

SPAM_TERMS = (
    "airdrop", "memecoin", "solana", "presale", "whitelist spot", "drop your wallet",
    "follow + rt + tag", "onlyfans", "casino", "betting", "forex signal", "dm me to buy",
    "free followers", "sugar daddy", "cashapp",
)


def _is_spam(text: str) -> bool:
    low = (text or "").lower()
    return any(term in low for term in SPAM_TERMS)


async def _search_candidates(client: Any, queries: list[str], per_query: int = 10) -> list[dict[str, Any]]:
    collected: dict[str, dict[str, Any]] = {}
    for q in queries:
        try:
            results = await client.search_tweet(q, product="Top", count=per_query)
            for t in results or []:
                tid = str(getattr(t, "id", ""))
                if not tid or tid in collected:
                    continue
                d = sync_bookmarks._extract_tweet_dict(t)
                if _is_spam(d["text"]):
                    continue
                d["likes"] = int(getattr(t, "favorite_count", 0) or 0)
                collected[tid] = d
            await asyncio.sleep(1.2)
        except Exception as exc:
            print(f"[scout] query warning ({q[:45]}...): {exc}", file=sys.stderr)
    return list(collected.values())


async def run_one_agent(client: Any, key: str, pack_index: int, min_score: int = 7, notify: bool = True) -> dict[str, int]:
    cfg = AGENTS[key]
    agent_id = cfg["id"]
    queries = cfg["packs"][pack_index % len(cfg["packs"])]

    try:
        candidates = await _search_candidates(client, queries, per_query=10)
        if not candidates:
            db.record_agent_run(agent_id, cfg["name"], cfg["emoji"], status="ok", scanned=0, kept=0, notified=0)
            return {"scanned": 0, "kept": 0, "notified": 0}

        existing = db.get_existing_tweet_ids([c["tweet_id"] for c in candidates])
        fresh = [c for c in candidates if c["tweet_id"] not in existing]
        if not fresh:
            db.record_agent_run(agent_id, cfg["name"], cfg["emoji"], status="ok", scanned=len(candidates), kept=0, notified=0)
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
                        f"🐦 {rec['tweet_url']}"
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
        )
        return {"scanned": len(candidates), "kept": len(kept_records), "notified": notified}
    except Exception as exc:
        db.record_agent_run(
            agent_id,
            cfg["name"],
            cfg["emoji"],
            status="error",
            last_error=str(exc)[:200],
        )
        print(f"[{agent_id}] ERROR: {exc}", file=sys.stderr)
        return {"scanned": 0, "kept": 0, "notified": 0}


async def run_scouts(agent_choice: str = "all", notify: bool = True) -> dict[str, dict[str, int]]:
    from twikit import Client

    cookie_file = sync_bookmarks._normalize_cookies_source()
    client = Client("en-US")
    client.load_cookies(str(cookie_file))

    pack_idx = (datetime.now(timezone.utc).hour // 2) % 3
    keys = list(AGENTS.keys()) if agent_choice == "all" else [agent_choice]
    out: dict[str, dict[str, int]] = {}
    for k in keys:
        if k in AGENTS:
            out[AGENTS[k]["id"]] = await run_one_agent(client, k, pack_idx, min_score=7, notify=notify)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 5 Specialized 24/7 Cloud X Discovery Agents")
    parser.add_argument("--agent", choices=["all", "ai", "cloud", "vpn", "hw", "learn"], default="all")
    parser.add_argument("--no-notify", action="store_true")
    args = parser.parse_args()

    res = asyncio.run(run_scouts(agent_choice=args.agent, notify=not args.no_notify))
    for name, stats in res.items():
        print(f"[{name}] scanned={stats['scanned']} kept={stats['kept']} notified={stats['notified']}")


if __name__ == "__main__":
    main()
