from __future__ import annotations

import argparse
import json
import random
import re
from typing import Any

import ai_engine
import db
import graph_analyzer
import orchestrator

SEED_STRATEGIES: dict[str, list[tuple[str, str]]] = {
    "ai": [
        ("x", '("free credits" OR "free API" OR "free tier" OR "AI羊毛") (LLM OR AI OR GPU OR Gemini OR Claude OR DeepSeek) -crypto -airdrop min_faves:15'),
        ("x", '("free pro" OR "free trial" OR "promo code" OR "no credit card") (AI OR IDE OR Cursor OR coding OR API) -crypto min_faves:15'),
        ("x", '(open source OR "open weights" OR github.com) ("AI agent" OR MCP OR "local LLM" OR inference) min_faves:45 lang:en'),
        ("x", '("free GPU" OR "free compute" OR "free credits") (Modal OR Groq OR Fireworks OR Together OR HuggingFace) min_faves:12'),
    ],
    "cloud": [
        ("x", '("always free" OR "free VPS" OR "unlimited VPS" OR "free server") (Oracle OR ARM OR KVM OR NAT OR Linux OR "no credit card") -crypto -"google cloud $300" min_faves:6 lang:en'),
        ("x", '("free tier" OR "always free" OR "free container" OR "free hosting") (startup OR indie OR "lesser known" OR Koyeb OR ClawCloud OR Serv00 OR FOSSVPS OR Leapcell OR Zeabur) -crypto min_faves:5 lang:en'),
        ("x", '("free VPS" OR "free Linux server" OR "free NAT VPS" OR "free KVM") (LowEndTalk OR LowEndBox OR github.com OR "open source" OR "for developers") -crypto min_faves:5 lang:en'),
        ("x", '("free tier" OR "free hosting" OR "Firebase Spark" OR "self-host") (Docker OR Postgres OR Coolify OR Dokploy OR "Cloudflare Workers" OR Neon) -crypto min_faves:10 lang:en'),
    ],
    "vpn": [
        ("x", '("free VPN" OR "VPN deal" OR "cheap VPN" OR "promo code") (Proton OR Mullvad OR Windscribe OR WireGuard) -crypto -airdrop min_faves:8 lang:en'),
        ("x", '("self-hosted VPN" OR Tailscale OR Headscale OR WireGuard OR "Cloudflare WARP") (free OR guide OR github.com) min_faves:15 lang:en'),
        ("x", '(Windscribe OR ProtonVPN OR Mullvad OR AdGuard) (free OR promo OR voucher OR deal) min_faves:8 lang:en'),
    ],
    "hw": [
        ("x", '(ESP32 OR "Raspberry Pi" OR STM32 OR "RISC-V" OR FPGA) (open source OR github.com OR free OR deal) min_faves:15 lang:en'),
        ("x", '("robotics" OR "humanoid" OR "LiDAR" OR "PCB" OR "firmware") (open source OR github.com OR CAD) min_faves:25 lang:en'),
        ("x", '("dev kit" OR "free hardware" OR "giveaway" OR "deal") (Raspberry Pi OR ESP32 OR GPU OR Jetson OR IoT) -crypto min_faves:10 lang:en'),
    ],
    "learn": [
        ("x", '("free course" OR "full course" OR "free book" OR "open course") (MIT OR Stanford OR CMU OR "machine learning" OR "systems") min_faves:35 lang:en'),
        ("x", '("research fellowship" OR "funded internship" OR "summer research" OR "grant") (AI OR CS OR engineering) min_faves:20 lang:en'),
        ("x", '("distributed systems" OR "compiler" OR "operating system" OR "database internals") (github.com OR free OR guide) min_faves:35 lang:en'),
    ],
    "grants": [
        ("x", '(hackathon) ("free credits" OR "API credits" OR "free tokens" OR "GPU credits" OR "compute grant") -crypto -web3 min_faves:10 lang:en'),
        ("x", '("research grant" OR "compute grant" OR "researcher access" OR "academic credits") (AI OR LLM OR GPU OR cloud) -crypto min_faves:12 lang:en'),
        ("x", '("startup credits" OR "builder grant" OR "developer grant") (AI OR API OR cloud OR OpenAI OR Anthropic OR Modal OR Groq) -crypto min_faves:12 lang:en'),
    ],
}


def ensure_seeded() -> None:
    with db.get_conn() as conn:
        for agent_key, pairs in SEED_STRATEGIES.items():
            for stype, query in pairs:
                conn.execute(
                    """
                    INSERT INTO agent_strategies (agent_key, source_type, query)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (agent_key, source_type, query) DO NOTHING
                    """,
                    (agent_key, stype, query),
                )
        conn.commit()


def pick_strategy(agent_key: str, source_type: str = "x", epsilon: float = 0.25) -> dict[str, Any] | None:
    """Epsilon-Greedy Multi-Armed Bandit: 75% exploit best-reward query, 25% explore least-run query."""
    ensure_seeded()
    with db.get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, query, runs, kept_total, reward
            FROM agent_strategies
            WHERE agent_key = %s AND source_type = %s AND active = TRUE
            ORDER BY reward DESC, runs ASC
            """,
            (agent_key, source_type),
        ).fetchall()
    if not rows:
        return None
    if random.random() < epsilon:
        # Explore least-tested strategy
        return min(rows, key=lambda r: (r["runs"], -r["reward"]))
    return rows[0]


def record_strategy_outcome(strategy_id: int | None, kept: int, live_verified: int = 0) -> None:
    if not strategy_id:
        return
    delta = (kept * 1.0) + (live_verified * 1.5) if kept > 0 else -0.35
    with db.get_conn() as conn:
        conn.execute(
            """
            UPDATE agent_strategies
            SET runs = runs + 1,
                kept_total = kept_total + %s,
                reward = GREATEST(0.0, (reward * 0.8) + %s),
                last_used_at = NOW()
            WHERE id = %s
            """,
            (kept, delta, strategy_id),
        )
        conn.commit()


EVOLVE_SYSTEM = (
    "You are Nemotron-3-Ultra, Chief Evolution Strategist for Vijay's 6 cloud X-search agents "
    "(ai, cloud, vpn, hw, learn, grants).\n"
    "Given Vijay's REAL claimed ('Done') deals, rejected ('Ignored') noise, top winning queries, and Knowledge Graph hubs, "
    "mutate up to 4 sharp, realistic X search queries (focusing on weak/low-yield agents).\n"
    "STRICT QUALITY RULES:\n"
    "- NEVER invent nonsense phrases like 'free ultra', duplicate words ('credits credits'), or generic spam.\n"
    "- NEVER target Google Cloud / GCP $300 billing trials, paid Claude/OpenAI subscriptions, mobile games, wallpapers, or crypto/trading.\n"
    "- For 'cloud': prioritize lesser-known/startup Always-Free VPS, unlimited VPS, Oracle-style ARM/KVM/NAT free servers, Firebase Spark, indie PaaS.\n"
    "- For 'grants': ONLY hackathons/programs that explicitly grant free API tokens, GPU compute, or cloud credits.\n"
    "- Keep each query concise (<140 chars), pure ASCII valid X search syntax with `-crypto -airdrop lang:en` (NEVER include `[agent|r=...]` or any label prefix!).\n"
    'Return ONLY JSON: {"mutations":[{"agent":"ai|cloud|vpn|hw|learn|grants","query":"valid X search query"}]}'
)

_LABEL_PREFIX_RE = re.compile(r"^(?:\s*\[[^\]]{1,32}\]\s*)+")


def _sanitize_mutated_query(q: str) -> str:
    """Strip hallucinated [agent|r=...] prefixes and normalize Unicode hyphens/quotes to ASCII for X search."""
    cleaned = _LABEL_PREFIX_RE.sub("", (q or "").strip())
    for ch in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015", "\u2212"):
        cleaned = cleaned.replace(ch, "-")
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_valid_mutated_query(q: str) -> bool:
    """Reject 8B-style hallucinated garbage, [label] prefixes, repeated words, or forbidden GCP $300 / paid-sub queries."""
    raw = (q or "").strip()
    if raw.startswith("[") or "\u2011" in raw:
        return False
    low = raw.lower()
    if len(low) < 18 or len(low) > 190:
        return False
    bad_phrases = ("free ultra", "google cloud", "gcp", "vertex ai", "claude pro", "chatgpt plus", "wallpaper", "android game")
    if any(bp in low for bp in bad_phrases):
        return False
    words = low.split()
    if any(words[i] == words[i + 1] for i in range(len(words) - 1)):
        return False
    return True


def purge_bad_strategies() -> int:
    """Deactivate any previously mutated garbage queries (e.g. 8B 'free ultra' or forbidden GCP queries)."""
    deactivated = 0
    with db.get_conn() as conn:
        rows = conn.execute("SELECT id, query FROM agent_strategies WHERE active = TRUE").fetchall()
        bad_ids = [r["id"] for r in rows if not _is_valid_mutated_query(r["query"])]
        if bad_ids:
            conn.execute("UPDATE agent_strategies SET active = FALSE WHERE id = ANY(%s)", (bad_ids,))
            deactivated = len(bad_ids)
        conn.commit()
    return deactivated


def evolve_strategies() -> dict[str, Any]:
    """
    Recursive Self-Improvement Cycle:
    1) Prunes underperforming strategies (runs >= 4 and reward < 0.35, always keeping >= 2 active per agent).
    2) Uses Cloudflare Workers AI (primary) / Groq (fallback) to synthesize 1 sharper query per agent
       from Vijay's actual Graphify hubs + top interests + winning queries.
    """
    ensure_seeded()
    pruned = 0
    added = 0

    with db.get_conn() as conn:
        for agent_key in SEED_STRATEGIES:
            active_rows = conn.execute(
                """
                SELECT id, reward, runs FROM agent_strategies
                WHERE agent_key = %s AND active = TRUE
                ORDER BY reward DESC
                """,
                (agent_key,),
            ).fetchall()
            if len(active_rows) > 3:
                for r in active_rows[3:]:
                    if r["runs"] >= 3 and r["reward"] < 0.50:
                        conn.execute("UPDATE agent_strategies SET active = FALSE WHERE id = %s", (r["id"],))
                        pruned += 1
                # Hard per-agent cap (8 active strategies max) to prevent bloat between weekly audits
                if len(active_rows) > 8:
                    drop_ids = [r["id"] for r in active_rows[8:]]
                    conn.execute("UPDATE agent_strategies SET active = FALSE WHERE id = ANY(%s)", (drop_ids,))
                    pruned += len(drop_ids)

        top_strats = conn.execute(
            """
            SELECT agent_key, query, reward FROM agent_strategies
            WHERE active = TRUE
            ORDER BY reward DESC
            LIMIT 10
            """
        ).fetchall()
        conn.commit()

    g_sum = graph_analyzer.get_cached_summary()
    p_sum = db.get_user_profile_summary()
    top_lines = "\n".join(f"- agent={r['agent_key']} (reward {r['reward']:.2f}) -> {r['query']}" for r in top_strats)

    with db.get_conn() as conn:
        done_rows = conn.execute(
            "SELECT source, offer_title FROM bookmarks WHERE status = 'done' ORDER BY bookmarked_at DESC LIMIT 8"
        ).fetchall()
        ign_rows = conn.execute(
            "SELECT source, offer_title FROM bookmarks WHERE status = 'ignored' ORDER BY bookmarked_at DESC LIMIT 8"
        ).fetchall()
    done_txt = "; ".join(f"{r['offer_title']}" for r in done_rows if r.get("offer_title")) or "None yet"
    ign_txt = "; ".join(f"{r['offer_title']}" for r in ign_rows if r.get("offer_title")) or "None yet"

    try:
        raw, provider = orchestrator.chief_orchestrate(
            EVOLVE_SYSTEM,
            f"Profile: {p_sum}\nGraph: {g_sum}\n\n"
            f"Vijay CLAIMED (Done): {done_txt}\n"
            f"Vijay REJECTED (Ignored): {ign_txt}\n\n"
            f"Top Current Queries:\n{top_lines}",
            role="ultra",
            interactive=False,
            json_mode=True,
            max_tokens=900,
            temperature=0.25,
        )
        parsed = ai_engine._extract_json(raw)
        mutations = parsed.get("mutations") or []
        with db.get_conn() as conn:
            for m in mutations[:5]:
                ak = str(m.get("agent") or "").strip().lower()
                q = _sanitize_mutated_query(str(m.get("query") or ""))
                if ak in SEED_STRATEGIES and _is_valid_mutated_query(q):
                    cur = conn.execute(
                        """
                        INSERT INTO agent_strategies (agent_key, source_type, query, reward)
                        VALUES (%s, 'x', %s, 1.2)
                        ON CONFLICT (agent_key, source_type, query) DO NOTHING
                        """,
                        (ak, q),
                    )
                    if cur.rowcount:
                        added += 1
            conn.commit()
    except Exception:
        provider = "skipped"

    return {"pruned": pruned, "evolved_new": added, "orchestrator": provider}


def get_evolution_stats() -> dict[str, Any]:
    with db.get_conn() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE active) AS active_strategies,
                COUNT(*) FILTER (WHERE NOT active) AS pruned_strategies,
                COALESCE(MAX(reward), 0) AS top_reward,
                COALESCE(SUM(kept_total), 0) AS total_kept_via_bandit
            FROM agent_strategies
            """
        ).fetchone()
        return {k: (round(float(v), 2) if k == "top_reward" else int(v or 0)) for k, v in (row or {}).items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Recursive Self-Improvement Cycle on Agent Strategies")
    parser.add_argument("--seed-only", action="store_true")
    args = parser.parse_args()
    if args.seed_only:
        ensure_seeded()
        print("Seeded:", get_evolution_stats())
        return
    res = evolve_strategies()
    print("[evolution]", res, get_evolution_stats())


if __name__ == "__main__":
    main()
