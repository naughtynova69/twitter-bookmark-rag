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

# Curated rotating search packs so every 2-hour cloud run covers fresh niches without hitting X rate limits
DEALS_QUERY_PACKS = [
    [
        '("free credits" OR "free API" OR "free tier") (AI OR LLM OR GPU OR cloud) -crypto -airdrop min_faves:15 lang:en',
        '("free pro" OR "free for students" OR "github student" OR "free license") (developer OR coding OR AI) -crypto min_faves:15 lang:en',
    ],
    [
        '("giveaway" OR "free access" OR "promo code") (IDE OR SaaS OR AI OR cloud OR server) -crypto -nft -casino min_faves:20 lang:en',
        '("free course" OR "free book" OR "open source alternative") (software engineering OR machine learning OR hardware) min_faves:25 lang:en',
    ],
    [
        '("free hardware" OR "dev kit" OR "free tier" OR "deal") (ESP32 OR Raspberry Pi OR FPGA OR GPU OR IoT OR microcontroller) min_faves:10 lang:en',
        '("no credit card" OR "100% free") (API OR hosting OR database OR AI tool) -crypto min_faves:15 lang:en',
    ],
]

INTEL_QUERY_PACKS = [
    [
        '(open source OR github.com) (AI agent OR LLM OR inference OR RAG OR MCP) min_faves:50 lang:en',
        '("systems engineering" OR "distributed systems" OR "compiler" OR "kernel" OR "architecture") (github.com OR blog OR paper) min_faves:40 lang:en',
    ],
    [
        '(ESP32 OR STM32 OR FPGA OR "RISC-V" OR "embedded" OR "IoT" OR PCB) (open source OR github.com OR guide) min_faves:20 lang:en',
        '(CUDA OR GPU OR Triton OR "quantization" OR "local LLM" OR "edge AI") (benchmark OR github.com OR release) min_faves:40 lang:en',
    ],
    [
        '("full course" OR "roadmap" OR "from scratch" OR "foundations") (AI OR ML OR "deep learning" OR "computer architecture" OR "OS") min_faves:50 lang:en',
        '("robotics" OR "electronics" OR "hardware hacking" OR "sensor" OR "firmware") (open source OR tutorial OR github.com) min_faves:25 lang:en',
    ],
]

SPAM_TERMS = (
    "airdrop", "memecoin", "solana", "presale", "whitelist spot", "drop your wallet",
    "follow + rt + tag", "onlyfans", "casino", "betting", "forex signal", "dm me to buy",
)


def _is_spam(text: str) -> bool:
    low = (text or "").lower()
    return any(term in low for term in SPAM_TERMS)


async def _search_candidates(client: Any, queries: list[str], per_query: int = 12) -> list[dict[str, Any]]:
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
            await asyncio.sleep(1.5)
        except Exception as exc:
            print(f"[scout] query warning ({q[:45]}...): {exc}", file=sys.stderr)
    return list(collected.values())


async def run_agent(client: Any, agent_role: str, pack_index: int, min_score: int = 7, notify: bool = True) -> dict[str, int]:
    packs = DEALS_QUERY_PACKS if agent_role == "deals" else INTEL_QUERY_PACKS
    queries = packs[pack_index % len(packs)]
    source = "agent_deals" if agent_role == "deals" else "agent_intel"

    candidates = await _search_candidates(client, queries, per_query=12)
    if not candidates:
        return {"scanned": 0, "kept": 0, "notified": 0}

    existing = db.get_existing_tweet_ids([c["tweet_id"] for c in candidates])
    fresh = [c for c in candidates if c["tweet_id"] not in existing]
    if not fresh:
        return {"scanned": len(candidates), "kept": 0, "notified": 0}

    scored = ai_engine.score_scout_batch(fresh, agent_role=agent_role)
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
            "source": source,
            "embedding": embedding,
            "notified": False,
        }
        db.upsert_bookmark(rec)
        kept_records.append(rec)

    # Verify offer pages concurrently for deals agent finds
    if agent_role == "deals" and kept_records and settings.VERIFY_OFFER_PAGES:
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
    alert_threshold = 8 if agent_role == "deals" else 9
    for rec in kept_records:
        if rec.get("live_status") == "expired":
            continue
        if notify and rec.get("worthwhile_score", 0) >= alert_threshold:
            if agent_role == "deals":
                ok = await sync_bookmarks.send_telegram_alert(rec)
            else:
                tweet_snip = (rec.get("text") or "").strip()[:420]
                ext_links = [u for u in (rec.get("urls") or []) if "x.com" not in u and "twitter.com" not in u][:2]
                links_line = ("\n🔗 Links: " + " | ".join(ext_links)) if ext_links else ""
                ok = await sync_bookmarks.send_telegram_text(
                    f"🧠 Tech Intel [{rec['worthwhile_score']}/10 | {rec['category'].upper()}]\n\n"
                    f"{rec['offer_title']}\n"
                    f"📝 @{rec.get('author_handle','?')}:\n{tweet_snip}{links_line}\n\n"
                    f"Takeaway: {rec['offer_summary']}\n"
                    f"🐦 {rec['tweet_url']}"
                )
            if ok:
                db.mark_notified([rec["tweet_id"]])
                notified += 1

    return {"scanned": len(candidates), "kept": len(kept_records), "notified": notified}


async def run_scouts(mode: str = "both", notify: bool = True) -> dict[str, dict[str, int]]:
    from twikit import Client

    cookie_file = sync_bookmarks._normalize_cookies_source()
    client = Client("en-US")
    client.load_cookies(str(cookie_file))

    # Rotate query pack based on UTC 2-hour slot
    pack_idx = (datetime.now(timezone.utc).hour // 2) % 3
    out: dict[str, dict[str, int]] = {}

    if mode in ("both", "deals"):
        out["agent_deals"] = await run_agent(client, "deals", pack_idx, min_score=7, notify=notify)
    if mode in ("both", "intel"):
        out["agent_intel"] = await run_agent(client, "intel", pack_idx, min_score=7, notify=notify)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 24/7 Cloud X Discovery Agents (Deals + Tech/AI/Hardware Intel)")
    parser.add_argument("--agent", choices=["both", "deals", "intel"], default="both")
    parser.add_argument("--no-notify", action="store_true")
    args = parser.parse_args()

    res = asyncio.run(run_scouts(mode=args.agent, notify=not args.no_notify))
    for name, stats in res.items():
        print(f"[{name}] scanned={stats['scanned']} kept={stats['kept']} notified={stats['notified']}")


if __name__ == "__main__":
    main()
