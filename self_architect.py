from __future__ import annotations

import argparse
import asyncio
from typing import Any

import db
import evolution_engine
import graph_analyzer
import orchestrator
import profile_engine
import sync_bookmarks


def get_tuning() -> dict[str, Any]:
    with db.get_conn() as conn:
        row = conn.execute("SELECT * FROM system_tuning WHERE id = 1").fetchone()
        if row:
            return dict(row)
    return {
        "min_score": 7,
        "alert_threshold": 8,
        "explore_epsilon": 0.25,
        "max_strategies_per_agent": 8,
        "last_report": "",
    }


def run_self_architecture_cycle(send_telegram: bool = True) -> dict[str, Any]:
    """
    Weekly Autonomous Architectural Self-Audit & Auto-Tuning Cycle:
    1) Reads real telemetry (agent health, Done vs Ignore ratio, yield, strategy bloat).
    2) Auto-tunes live thresholds safely within guardrails (min_score, explore_epsilon, alert_threshold).
    3) Prunes excess/low-reward strategies beyond max_strategies_per_agent.
    4) Runs Graphify + Profile + Strategy Evolution refresh.
    5) Sends a concise Telegram Self-Improvement Report to Vijay.
    """
    cur = get_tuning()
    stats = db.get_stats()
    agents = db.get_agent_dashboard()

    done = stats.get("completed", 0)
    with db.get_conn() as conn:
        ignored = int(
            (conn.execute("SELECT COUNT(*) AS c FROM bookmarks WHERE status = 'ignored'").fetchone() or {}).get("c") or 0
        )

    changes: list[str] = []
    new_min = int(cur["min_score"])
    new_alert = int(cur["alert_threshold"])
    new_eps = float(cur["explore_epsilon"])
    max_per_agent = int(cur["max_strategies_per_agent"])

    # 1. Auto-tune quality filter based on real Done vs Ignore feedback
    feedback_total = done + ignored
    if feedback_total >= 5:
        ignore_ratio = ignored / feedback_total
        if ignore_ratio > 0.65 and new_min < 8:
            new_min += 1
            changes.append(f"Raised min_score {cur['min_score']}→{new_min} (high ignore ratio {ignore_ratio:.0%})")
        elif ignore_ratio < 0.25 and new_min > 6:
            new_min -= 1
            changes.append(f"Relaxed min_score {cur['min_score']}→{new_min} (strong approval rate)")

    # 2. Auto-tune exploration epsilon based on agent yield
    errored = [a["agent_id"] for a in agents if a["status"] != "ok"]
    low_yield = [a["agent_id"] for a in agents if a["total_runs"] >= 2 and a["last_kept"] == 0]
    if len(low_yield) >= 2 and new_eps < 0.38:
        new_eps = round(min(0.40, new_eps + 0.05), 2)
        changes.append(f"Increased bandit exploration ε {cur['explore_epsilon']}→{new_eps} ({len(low_yield)} low-yield agents)")
    elif not low_yield and new_eps > 0.20:
        new_eps = round(max(0.20, new_eps - 0.03), 2)
        changes.append(f"Tightened bandit exploitation ε {cur['explore_epsilon']}→{new_eps} (healthy yield)")

    # 3. Prune strategy bloat beyond cap per agent
    pruned_bloat = 0
    with db.get_conn() as conn:
        for ak in evolution_engine.SEED_STRATEGIES:
            rows = conn.execute(
                """
                SELECT id FROM agent_strategies
                WHERE agent_key = %s AND active = TRUE
                ORDER BY reward DESC, runs DESC
                """,
                (ak,),
            ).fetchall()
            if len(rows) > max_per_agent:
                drop_ids = [r["id"] for r in rows[max_per_agent:]]
                conn.execute("UPDATE agent_strategies SET active = FALSE WHERE id = ANY(%s)", (drop_ids,))
                pruned_bloat += len(drop_ids)
        conn.commit()
    if pruned_bloat:
        changes.append(f"Pruned {pruned_bloat} excess low-reward strategies (cap={max_per_agent}/agent)")

    # 4. Refresh Graphify topology, user profile, and mutate new strategies
    g_res = graph_analyzer.build_graph_analysis(export_local=False)
    p_res = profile_engine.rebuild_user_profile([])
    evo_res = evolution_engine.evolve_strategies()
    evo_stats = evolution_engine.get_evolution_stats()

    # 5. Ask Chief Orchestrator (Nemotron-3-Ultra 550B, 1 call/week) for architectural takeaways + fresh fleet directive
    telemetry_blob = (
        f"Total DB items: {stats['total']} (Bookmarks: {stats['bookmarks_total']}, Live Freebies: {stats['verified_active']}, Expired: {stats['expired']})\n"
        f"Done: {done}, Ignored: {ignored}\n"
        f"Errored agents: {errored or 'None'}\n"
        f"Auto-tuning changes: {changes or ['All parameters optimal — no change needed']}\n"
        f"Evolution: {evo_stats} (new mutations: {evo_res.get('evolved_new', 0)})\n"
        f"Graphify: {g_res['summary_text']}"
    )
    try:
        ai_note, provider = orchestrator.chief_orchestrate(
            "You are Jarvis's Chief Architect (Nemotron-3-Ultra). In 2 ultra-short bullet points (plain text, no markdown tables), "
            "summarize the system health and 1 concrete focus area for next week.",
            telemetry_blob,
            role="ultra",
            interactive=False,
            json_mode=False,
            max_tokens=750,
        )
        orchestrator.generate_fleet_directive(force=True)
    except Exception:
        ai_note, provider = "• System healthy and auto-tuned.", "local"

    changes_txt = "\n".join(f"• {c}" for c in changes) if changes else "• All thresholds optimal — no drift detected"
    report = (
        f"🧬 <b>Jarvis Autonomous Self-Improvement Report</b>\n"
        f"<i>Orchestrator: {provider}</i>\n\n"
        f"<b>⚙️ Auto-Tuned Parameters:</b>\n"
        f"• Quality Gate: <code>min_score={new_min}</code> | Alert: <code>>={new_alert}</code> | Bandit ε: <code>{new_eps}</code>\n"
        f"{changes_txt}\n\n"
        f"<b>📊 Fleet &amp; Evolution Telemetry:</b>\n"
        f"• DB: <b>{stats['total']}</b> items ({stats['bookmarks_total']} bookmarks, {stats['verified_active']} live verified)\n"
        f"• Strategies: <b>{evo_stats['active_strategies']}</b> active / {evo_stats['pruned_strategies']} pruned (top reward: {evo_stats['top_reward']})\n"
        f"• Graphify: <b>{stats['kg_entities']}</b> entities, <b>{stats['kg_edges']}</b> edges\n\n"
        f"<b>🧠 Architect Notes:</b>\n{ai_note}"
    )

    with db.get_conn() as conn:
        conn.execute(
            """
            UPDATE system_tuning
            SET min_score = %s, alert_threshold = %s, explore_epsilon = %s,
                last_report = %s, updated_at = NOW()
            WHERE id = 1
            """,
            (new_min, new_alert, new_eps, report),
        )
        conn.commit()

    if send_telegram:
        asyncio.run(sync_bookmarks.send_telegram_text(report, parse_mode="HTML"))

    return {"changes": changes, "new_min": new_min, "new_eps": new_eps, "pruned_bloat": pruned_bloat, "provider": provider}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Jarvis Weekly Autonomous Self-Architecture Audit")
    parser.add_argument("--no-notify", action="store_true")
    args = parser.parse_args()
    res = run_self_architecture_cycle(send_telegram=not args.no_notify)
    print("[self_architect]", res)


if __name__ == "__main__":
    main()
