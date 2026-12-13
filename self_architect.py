from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from typing import Any

import httpx

import ai_engine
import db
import evolution_engine
import graph_analyzer
import orchestrator
import profile_engine
import sync_bookmarks


def ensure_learned_rules_table() -> None:
    with db.get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS learned_rules (
                id INTEGER PRIMARY KEY DEFAULT 1,
                keep_rules JSONB NOT NULL DEFAULT '[]'::jsonb,
                drop_rules JSONB NOT NULL DEFAULT '[]'::jsonb,
                prompt_patch TEXT NOT NULL DEFAULT '',
                feedback_hash TEXT NOT NULL DEFAULT '',
                provider TEXT NOT NULL DEFAULT '',
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )
        conn.commit()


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


def _auto_demote_ignored_authors() -> int:
    """Automatically downgrade tracked X accounts whose posts Vijay marked 'ignored' and never claimed."""
    demoted = 0
    with db.get_conn() as conn:
        rows = conn.execute(
            """
            SELECT LOWER(author_handle) AS h,
                   COUNT(*) FILTER (WHERE status = 'ignored') AS ign,
                   COUNT(*) FILTER (WHERE status = 'done') AS done
            FROM bookmarks
            WHERE author_handle IS NOT NULL AND author_handle <> ''
            GROUP BY LOWER(author_handle)
            HAVING COUNT(*) FILTER (WHERE status = 'ignored') >= 1
               AND COUNT(*) FILTER (WHERE status = 'done') = 0
            """
        ).fetchall()
        for r in rows:
            cur = conn.execute(
                """
                UPDATE tracked_accounts
                SET tier = 'C', signal_score = LEAST(signal_score, 2.5)
                WHERE LOWER(handle) = %s AND tier <> 'C'
                """,
                (r["h"],),
            )
            demoted += int(cur.rowcount or 0)
        conn.commit()
    return demoted


RUBRIC_SYSTEM = (
    "You are Nemotron-3-Ultra, Chief Architect of Vijay's Jarvis Intelligence Engine.\n"
    "Analyze Vijay's REAL claimed ('Done') deals vs rejected ('Ignored') noise and synthesize crisp, "
    "concrete scoring rules that will be injected directly into Jarvis's worker prompts.\n"
    "Always preserve Vijay's hard rules:\n"
    "- KEEP: indie/startup Always-Free VPS, Oracle-style compute, $0 AI/GPU API credits, Firebase Spark, "
    "token-granting hackathons, $0-out-of-pocket paid AI subscription coupons/vouchers (no upfront payment required), "
    "and developer platform starter-plan trials/free credit packs Vijay has not tried yet (e.g. Modal $30, PaaS starter trials).\n"
    "- REJECT: offers gated behind an EXISTING paid Claude Pro / ChatGPT Plus subscription, GCP $300 billing-account trials, "
    "mobile games, wallpaper apps, OS skins, crypto/trading noise, and generic hackathons with no free tokens/grants.\n"
    'Return ONLY JSON: {"keep_rules":["rule1","rule2","rule3"],"drop_rules":["rule1","rule2","rule3"]}'
)


def distill_learned_rules(force: bool = False) -> dict[str, Any]:
    """
    True Prompt/Rubric Self-Evolution (Priority #1: Nemotron-3-Ultra 550B):
    Reads Vijay's Done vs Ignored items + top bookmarks, distills live KEEP/DROP rules into Neon `learned_rules`,
    and only spends 1 API call when feedback actually changed!
    """
    ensure_learned_rules_table()
    with db.get_conn() as conn:
        done_rows = conn.execute(
            "SELECT author_handle, source, offer_title, offer_summary FROM bookmarks WHERE status = 'done' ORDER BY bookmarked_at DESC LIMIT 12"
        ).fetchall()
        ign_rows = conn.execute(
            "SELECT author_handle, source, offer_title, offer_summary FROM bookmarks WHERE status = 'ignored' ORDER BY bookmarked_at DESC LIMIT 12"
        ).fetchall()
        cur_row = conn.execute("SELECT feedback_hash, prompt_patch FROM learned_rules WHERE id = 1").fetchone()

    sig_src = json.dumps(
        {
            "done": [r["offer_title"] for r in done_rows],
            "ign": [r["offer_title"] for r in ign_rows],
        },
        sort_keys=True,
    )
    fhash = hashlib.sha256(sig_src.encode("utf-8")).hexdigest()[:20]
    if not force and cur_row and cur_row.get("feedback_hash") == fhash and cur_row.get("prompt_patch"):
        return {"updated": False, "reason": "no new feedback", "prompt_patch": cur_row["prompt_patch"]}

    done_blob = "\n".join(f"- @{r['author_handle']} [{r['source']}]: {r['offer_title']}" for r in done_rows) or "- None yet"
    ign_blob = "\n".join(f"- @{r['author_handle']} [{r['source']}]: {r['offer_title']}" for r in ign_rows) or "- None yet"

    raw, provider = orchestrator.chief_orchestrate(
        RUBRIC_SYSTEM,
        f"CLAIMED (Done):\n{done_blob}\n\nREJECTED (Ignored):\n{ign_blob}",
        role="ultra",
        interactive=False,
        json_mode=True,
        max_tokens=850,
        temperature=0.2,
    )
    try:
        data = ai_engine._extract_json(raw)
        keep_r = [str(x).strip() for x in (data.get("keep_rules") or []) if str(x).strip()][:5]
        drop_r = [str(x).strip() for x in (data.get("drop_rules") or []) if str(x).strip()][:5]
    except Exception:
        keep_r = [
            "Prioritize lesser-known/startup Always-Free VPS, unlimited VPS, Oracle-style compute, and Firebase Spark.",
            "Prioritize $0 AI/GPU API credits, student/dev packs, and token-granting hackathons.",
        ]
        drop_r = [
            "Drop Google Cloud / Vertex AI $300 billing-account trials and paid Claude/OpenAI subscriptions.",
            "Drop mobile games, wallpaper apps, OS skins, crypto/trading setups, and engagement bait.",
        ]

    patch_lines = ["ALWAYS BOOST (8-10):"] + [f"- {r}" for r in keep_r] + ["ALWAYS REJECT (0-3):"] + [f"- {r}" for r in drop_r]
    patch = "\n".join(patch_lines)

    with db.get_conn() as conn:
        conn.execute(
            """
            INSERT INTO learned_rules (id, keep_rules, drop_rules, prompt_patch, feedback_hash, provider, updated_at)
            VALUES (1, %s::jsonb, %s::jsonb, %s, %s, %s, NOW())
            ON CONFLICT (id) DO UPDATE SET
                keep_rules = EXCLUDED.keep_rules,
                drop_rules = EXCLUDED.drop_rules,
                prompt_patch = EXCLUDED.prompt_patch,
                feedback_hash = EXCLUDED.feedback_hash,
                provider = EXCLUDED.provider,
                updated_at = NOW()
            """,
            (json.dumps(keep_r), json.dumps(drop_r), patch, fhash, provider),
        )
        conn.commit()
    return {"updated": True, "provider": provider, "keep_count": len(keep_r), "drop_count": len(drop_r), "prompt_patch": patch}


def _open_self_diagnosis_issue(anomalies: list[str], diagnosis_md: str) -> str | None:
    """
    Open a deduplicated GitHub Issue on Vijay's repo whenever real architectural anomalies occur
    (uses built-in GitHub Actions GITHUB_TOKEN or GITHUB_PAT — zero extra secrets needed!).
    """
    token = (os.getenv("GITHUB_TOKEN") or os.getenv("GITHUB_PAT") or "").strip()
    repo = (os.getenv("GITHUB_REPOSITORY") or os.getenv("GITHUB_REPO") or "naughtynova69/twitter-bookmark-rag").strip()
    if not token or not anomalies:
        return None

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "Jarvis-Self-Architect/2.0",
    }
    title = f"[Jarvis Self-Architect] Auto-Diagnosis: {anomalies[0][:68]}"
    try:
        with httpx.Client(timeout=15.0, headers=headers) as hc:
            # Avoid duplicate open issues with the same prefix
            existing = hc.get(f"https://api.github.com/repos/{repo}/issues", params={"state": "open", "per_page": 20})
            if existing.status_code == 200:
                for iss in existing.json() or []:
                    if str(iss.get("title") or "").startswith("[Jarvis Self-Architect]"):
                        return str(iss.get("html_url") or "")
            body = (
                "## Autonomous Anomaly Detection (Nemotron-3-Ultra Chief Architect)\n\n"
                "### Detected Issues\n"
                + "\n".join(f"- {a}" for a in anomalies)
                + "\n\n### Root-Cause Diagnosis & Proposed Code Fix\n"
                + diagnosis_md
                + "\n\n---\n*Opened automatically by `self_architect.py`.*"
            )
            created = hc.post(
                f"https://api.github.com/repos/{repo}/issues",
                json={"title": title, "body": body},
            )
            if created.status_code in (200, 201):
                return str(created.json().get("html_url") or "")
    except Exception:
        pass
    return None


def run_self_architecture_cycle(send_telegram: bool = True, force_rubric: bool = False) -> dict[str, Any]:
    """
    Real Recursive Self-Improvement Cycle (Priority #1: Nemotron-3-Ultra 550B):
    1) Purges hallucinated/forbidden bandit strategies & auto-demotes ignored X authors.
    2) Distills live KEEP/DROP scoring rules from Vijay's real Done/Ignore feedback into Neon `learned_rules`
       (automatically injected into `score_scout_batch()` and `timeline_harvester.py`!).
    3) Safely auto-tunes `min_score` & `explore_epsilon` within guardrails.
    4) Refreshes Graphify topology, User Profile, Nemotron-3-Ultra query mutations, and Fleet Directive.
    5) Detects real anomalies (errored/0-yield agents, stale timeline, high ignore ratio) and opens a
       deduplicated GitHub Issue with Nemotron-3-Ultra's root-cause code fix proposal!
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
    purged_bad = evolution_engine.purge_bad_strategies()
    if purged_bad:
        changes.append(f"Purged {purged_bad} low-quality/forbidden bandit queries")

    demoted_authors = _auto_demote_ignored_authors()
    if demoted_authors:
        changes.append(f"Auto-demoted {demoted_authors} ignored X account(s) to C-Tier")

    rubric_res = distill_learned_rules(force=force_rubric)
    if rubric_res.get("updated"):
        changes.append(
            f"Rewrote live scoring rubric ({rubric_res['keep_count']} KEEP / {rubric_res['drop_count']} DROP rules via Nemotron-3-Ultra)"
        )

    new_min = int(cur["min_score"])
    new_alert = int(cur["alert_threshold"])
    new_eps = float(cur["explore_epsilon"])
    max_per_agent = int(cur["max_strategies_per_agent"])

    # Auto-tune quality filter based on real Done vs Ignore feedback
    feedback_total = done + ignored
    ignore_ratio = (ignored / feedback_total) if feedback_total else 0.0
    if feedback_total >= 5:
        if ignore_ratio > 0.65 and new_min < 8:
            new_min += 1
            changes.append(f"Raised min_score {cur['min_score']}→{new_min} (high ignore ratio {ignore_ratio:.0%})")
        elif ignore_ratio < 0.25 and new_min > 6:
            new_min -= 1
            changes.append(f"Relaxed min_score {cur['min_score']}→{new_min} (strong approval rate)")

    # Detect real anomalies for autonomous GitHub Issue diagnosis
    errored = [a["agent_id"] for a in agents if a["status"] != "ok"]
    low_yield = [a["agent_id"] for a in agents if a["total_runs"] >= 3 and a["last_kept"] == 0]
    anomalies: list[str] = []
    if errored:
        anomalies.append(f"Errored agents: {', '.join(errored)}")
    if len(low_yield) >= 3:
        anomalies.append(f"{len(low_yield)} agents yielded 0 kept items on last sweep: {', '.join(low_yield)}")
    if feedback_total >= 8 and ignore_ratio > 0.55:
        anomalies.append(f"High user ignore rate ({ignore_ratio:.0%}: {ignored} ignored vs {done} done)")

    if len(low_yield) >= 2 and new_eps < 0.38:
        new_eps = round(min(0.40, new_eps + 0.05), 2)
        changes.append(f"Increased bandit exploration ε {cur['explore_epsilon']}→{new_eps} ({len(low_yield)} low-yield agents)")
    elif not low_yield and new_eps > 0.20:
        new_eps = round(max(0.20, new_eps - 0.03), 2)
        changes.append(f"Tightened bandit exploitation ε {cur['explore_epsilon']}→{new_eps} (healthy yield)")

    # Refresh Graphify topology, user profile, and mutate fresh Nemotron-3-Ultra queries
    g_res = graph_analyzer.build_graph_analysis(export_local=False)
    profile_engine.rebuild_user_profile([])
    evo_res = evolution_engine.evolve_strategies()
    evo_stats = evolution_engine.get_evolution_stats()

    telemetry_blob = (
        f"Total DB: {stats['total']} (Bookmarks: {stats['bookmarks_total']}, HomeTimeline: {stats.get('home_timeline', 0)}, Live: {stats['verified_active']})\n"
        f"Done: {done}, Ignored: {ignored} | Anomalies: {anomalies or 'None'}\n"
        f"Changes applied: {changes or ['No drift']}\n"
        f"Evolution: {evo_stats} (new Nemotron-3-Ultra mutations: {evo_res.get('evolved_new', 0)})\n"
        f"Graphify: {g_res['summary_text']}"
    )
    try:
        ai_note, provider = orchestrator.chief_orchestrate(
            "You are Nemotron-3-Ultra, Chief Architect of Jarvis. Give 2 ultra-short, concrete engineering bullet points "
            "(plain text, no markdown tables): (1) real system impact this cycle, (2) exact code/query fix needed for any anomaly.",
            telemetry_blob,
            role="ultra",
            interactive=False,
            json_mode=False,
            max_tokens=750,
        )
        orchestrator.generate_fleet_directive(force=True)
    except Exception:
        ai_note, provider = "• System audited and rubric updated.", "local"

    issue_url = _open_self_diagnosis_issue(anomalies, ai_note) if anomalies else None
    if issue_url:
        changes.append(f"Opened GitHub Self-Diagnosis Issue: {issue_url}")

    changes_txt = "\n".join(f"• {c}" for c in changes) if changes else "• All thresholds & rubrics optimal"
    report = (
        f"🧬 <b>Jarvis Autonomous Self-Improvement Report</b>\n"
        f"<i>Chief Architect: {provider}</i>\n\n"
        f"<b>⚙️ Real Improvements Applied Automatically:</b>\n"
        f"• Quality Gate: <code>min_score={new_min}</code> | Alert: <code>&gt;={new_alert}</code> | Bandit ε: <code>{new_eps}</code>\n"
        f"{changes_txt}\n\n"
        f"<b>📊 Fleet &amp; Evolution Telemetry:</b>\n"
        f"• DB: <b>{stats['total']}</b> items ({stats.get('home_timeline', 0)} timeline, {stats['bookmarks_total']} bookmarks, {stats['verified_active']} live)\n"
        f"• Strategies: <b>{evo_stats['active_strategies']}</b> active / {evo_stats['pruned_strategies']} pruned (top reward: {evo_stats['top_reward']})\n"
        f"• Graphify: <b>{stats['kg_entities']}</b> entities, <b>{stats['kg_edges']}</b> edges\n\n"
        f"<b>🧠 Nemotron-3-Ultra Architect Notes:</b>\n{ai_note}"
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

    return {
        "changes": changes,
        "purged_bad": purged_bad,
        "demoted_authors": demoted_authors,
        "rubric_updated": bool(rubric_res.get("updated")),
        "issue_url": issue_url,
        "provider": provider,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Jarvis Autonomous Self-Architecture Audit")
    parser.add_argument("--no-notify", action="store_true")
    parser.add_argument("--force-rubric", action="store_true")
    args = parser.parse_args()
    res = run_self_architecture_cycle(send_telegram=not args.no_notify, force_rubric=args.force_rubric)
    print("[self_architect]", res)


if __name__ == "__main__":
    main()
