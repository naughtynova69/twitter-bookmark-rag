from __future__ import annotations

import asyncio
import html
import json
import os
import re
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import httpx

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import account_registry
import ai_engine
import browser_inspector
import calm_notifier
import db
import evolution_engine
import graph_analyzer
import media_engine
import orchestrator
import profile_engine
import search_engine
import self_architect
import voice_engine
from config import settings

TG_API = f"https://api.telegram.org/bot{settings.TELEGRAM_BOT_TOKEN}"
WEBHOOK_SECRET = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()
GITHUB_REPO = os.getenv("GITHUB_REPO", "").strip()
GITHUB_PAT = os.getenv("GITHUB_PAT", "").strip()

PAGE_SIZE = 3
TOP_LIMIT = 10


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=False)


def _format_llm_html(raw: str) -> str:
    """Convert any stray Markdown/HTML from the LLM into clean, crash-proof Telegram HTML."""
    txt = (raw or "").replace("<br>", "\n").replace("<br/>", "\n").replace("<br />", "\n")
    # Remove markdown table separator lines
    txt = re.sub(r"^\s*\|?[\s:\-]+\|[\s:\-\|]*$", "", txt, flags=re.MULTILINE)
    # Convert ### headings to bold lines
    txt = re.sub(r"^\s*#{1,6}\s*(.+)$", r"<b>\1</b>", txt, flags=re.MULTILINE)
    # Convert **bold** to <b>bold</b>
    txt = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", txt)
    # Escape everything first, then restore safe Telegram tags (<b>, </b>, <i>, </i>, <code>, </code>)
    txt = html.escape(txt, quote=False)
    for tag in ("b", "i", "code"):
        txt = txt.replace(f"&lt;{tag}&gt;", f"<{tag}>").replace(f"&lt;/{tag}&gt;", f"</{tag}>")
    # Collapse 3+ blank lines
    txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
    return txt


def _tg_call(method: str, payload: dict[str, Any]) -> None:
    if not settings.TELEGRAM_BOT_TOKEN:
        return
    with httpx.Client(timeout=15.0) as client:
        resp = client.post(f"{TG_API}/{method}", json=payload)
        if resp.status_code != 200 and payload.get("parse_mode"):
            fallback = {k: v for k, v in payload.items() if k != "parse_mode"}
            resp = client.post(f"{TG_API}/{method}", json=fallback)
        if resp.status_code != 200:
            print(f"[telegram] {method} error {resp.status_code}: {resp.text[:200]}", file=sys.stderr)


def _send(
    chat_id: int | str,
    text: str,
    reply_markup: dict[str, Any] | None = None,
    parse_mode: str | None = "HTML",
) -> None:
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": text[:4000],
        "disable_web_page_preview": True,
    }
    if reply_markup:
        payload["reply_markup"] = reply_markup
    if parse_mode:
        payload["parse_mode"] = parse_mode
    _tg_call("sendMessage", payload)


def _is_authorized(chat_id: int | str) -> bool:
    if not settings.TELEGRAM_CHAT_ID:
        return True
    return str(chat_id) == settings.TELEGRAM_CHAT_ID


def _persistent_keyboard() -> dict[str, Any]:
    """Always-visible bottom button dock right beside the Telegram Menu button."""
    return {
        "keyboard": [
            [{"text": "🔎 Search"}, {"text": "🔖 Bookmarks"}, {"text": "🎯 For You"}],
            [{"text": "🤖 Agents"}, {"text": "🤖 AI"}, {"text": "☁️ VPS"}],
            [{"text": "🛡 VPN"}, {"text": "🔧 HW & IoT"}, {"text": "📚 Learn"}],
            [{"text": "🏆 Grants"}, {"text": "✉️ Outreach"}, {"text": "📋 Digest"}],
        ],
        "resize_keyboard": True,
        "is_persistent": True,
    }


def _progress_bar(pct: int, width: int = 10) -> str:
    filled = max(0, min(width, round(pct / 100 * width)))
    return "█" * filled + "░" * (width - filled) + f" {pct}%"


AGENT_META = [
    ("agent_ai", "🤖", "AI & Frontier Models", "/ai"),
    ("agent_cloud", "☁️", "VPS, Cloud & Hosting", "/vps"),
    ("agent_vpn", "🛡", "VPN, Privacy & Network", "/vpn"),
    ("agent_hw", "🔧", "Hardware, IoT & Embedded", "/hw"),
    ("agent_learn", "📚", "SWE, Systems & Learning", "/learn"),
    ("agent_grants", "🏆", "Hackathons & Grants", "/grants"),
]


def _main_menu_kb() -> dict[str, Any]:
    return _persistent_keyboard()


def _live_badge(status: str) -> str:
    return {
        "active": "🟢 LIVE",
        "waitlist": "🟡 WAITLIST",
        "gated": "🔐 LOGIN-GATED",
        "expired": "🔴 EXPIRED",
    }.get((status or "").lower(), "⚪ UNVERIFIED")


def _format_item_card(t: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Rich Stark-grade card with full tweet text, top reply, links, steps, and action buttons."""
    title = _esc(t.get("offer_title") or "Bookmark")
    handle = _esc(t.get("author_handle") or "unknown")
    tweet_text = _esc((t.get("text") or "").strip()[:420])
    score = float(t.get("personal_score") or t.get("worthwhile_score") or 7.0)
    prio = (t.get("priority") or "medium").upper()
    badge = _live_badge(t.get("live_status") or "")
    rv = (t.get("reply_verdict") or "unconfirmed").lower()
    rv_badge = {
        "working": "✅ VERIFIED WORKING",
        "patched": "🛑 PATCHED",
        "bait": "🚫 BAIT",
    }.get(rv, "⚪ UNCONFIRMED")
    rv_note = f"\n<b>🧪 Reply Check:</b> {_esc(t['verdict_reason'])}" if t.get("verdict_reason") else ""

    steps = t.get("action_steps") or []
    steps_block = (
        "\n<b>✅ Steps:</b>\n" + "\n".join(f"  • {_esc(s)}" for s in steps[:4])
        if steps
        else ""
    )

    page_block = (
        f"\n<b>🔍 Live Page:</b> {_esc(t['page_summary'][:200])}"
        if t.get("page_summary")
        else ""
    )

    comments = t.get("top_comments") or []
    comment_block = ""
    if comments:
        c0 = comments[0]
        comment_block = (
            f"\n<b>💬 Top Reply (@{_esc(c0.get('author','?'))}):</b> "
            f"{_esc((c0.get('text') or '')[:180])}"
        )

    ext_urls = [u for u in (t.get("urls") or []) if "x.com" not in u and "twitter.com" not in u][:2]
    links_block = (
        "\n<b>🔗 Offer Links:</b> " + " | ".join(_esc(u) for u in ext_urls)
        if ext_urls
        else ""
    )

    deadline_block = f"\n<b>⏰ Deadline:</b> {_esc(t['deadline'])}" if t.get("deadline") else ""

    text = (
        f"<b>{title}</b>\n"
        f"<i>Match {score:.1f}/10 · {prio} · {badge} · {rv_badge}</i>\n\n"
        f"<b>📝 @{handle}:</b>\n{tweet_text}"
        f"{rv_note}{comment_block}{page_block}{steps_block}{deadline_block}{links_block}\n"
        f"🐦 {_esc(t.get('tweet_url') or '')}"
    )

    kb = {
        "inline_keyboard": [
            [
                {"text": "✅ Done", "callback_data": f"status:done:{t['tweet_id']}"},
                {"text": "🚫 Ignore", "callback_data": f"status:ignored:{t['tweet_id']}"},
                {"text": "🔍 Re-check", "callback_data": f"verify:{t['tweet_id']}"},
            ]
        ]
    }
    return text, kb


def _send_paginated_list(chat_id: int | str, kind: str, offset: int = 0) -> None:
    offset = max(0, min(offset, TOP_LIMIT - 1))
    remaining = max(0, TOP_LIMIT - offset)
    fetch_n = min(PAGE_SIZE, remaining)

    if kind == "bookmarks":
        items = db.list_my_bookmarks(limit=fetch_n, offset=offset)
        header = "🔖 <b>My X Bookmarks Only</b>"
    elif kind == "foryou":
        items = db.list_for_you(limit=fetch_n, offset=offset)
        header = "🎯 <b>Top 10 Picks For You</b>"
    elif kind == "todo":
        items = db.list_pending_freebies(limit=fetch_n, offset=offset)
        header = "🎁 <b>Top 10 Priority Freebies</b>"
    elif kind == "agent_ai":
        items = db.list_by_source("agent_ai", limit=fetch_n, offset=offset)
        header = "🤖 <b>Agent 1 — Top 10 AI & Models</b>"
    elif kind == "agent_cloud":
        items = db.list_by_source("agent_cloud", limit=fetch_n, offset=offset)
        header = "☁️ <b>Agent 2 — Top 10 VPS & Cloud Deals</b>"
    elif kind == "agent_vpn":
        items = db.list_by_source("agent_vpn", limit=fetch_n, offset=offset)
        header = "🛡 <b>Agent 3 — Top 10 VPN & Privacy Deals</b>"
    elif kind == "agent_hw":
        items = db.list_by_source("agent_hw", limit=fetch_n, offset=offset)
        header = "🔧 <b>Agent 4 — Top 10 Hardware & IoT</b>"
    elif kind == "agent_learn":
        items = db.list_by_source("agent_learn", limit=fetch_n, offset=offset)
        header = "📚 <b>Agent 5 — Top 10 SWE & Learning</b>"
    elif kind == "agent_grants":
        items = db.list_by_source("agent_grants", limit=fetch_n, offset=offset)
        header = "🏆 <b>Agent 6 — Top 10 Token Hackathons & Grants</b>"
    elif kind == "deals":
        items = db.list_by_source("agent_deals", limit=fetch_n, offset=offset)
        header = "🔥 <b>Top 10 Cloud Deals</b>"
    else:
        items = db.list_by_source("agent_intel", limit=fetch_n, offset=offset)
        header = "🧠 <b>Top 10 Cloud Tech Intel</b>"

    if not items:
        _send(chat_id, f"{header}\n\nNo more items in Top 10!", reply_markup=_main_menu_kb())
        return

    _send(chat_id, f"{header} <i>(Showing #{offset + 1}–#{offset + len(items)} of Top {TOP_LIMIT})</i>")
    for item in items:
        card_text, card_kb = _format_item_card(item)
        _send(chat_id, card_text, reply_markup=card_kb)

    nav_row = []
    if offset >= PAGE_SIZE:
        nav_row.append({"text": "⬅️ Prev", "callback_data": f"nav:{kind}:{offset - PAGE_SIZE}"})
    if len(items) == fetch_n and (offset + len(items)) < TOP_LIMIT:
        nav_row.append({"text": "Next ➡️", "callback_data": f"nav:{kind}:{offset + PAGE_SIZE}"})
    nav_row.append({"text": "🤖 Agents", "callback_data": "nav:agents:0"})
    _send(chat_id, f"<i>Top {TOP_LIMIT} Priority Queue</i>", reply_markup={"inline_keyboard": [nav_row]})


def _send_agents_dashboard(chat_id: int | str) -> None:
    """Stark-grade Web Agents Mission Control UI with live Automation Fullness meter."""
    s = db.get_stats()
    runs = {r["agent_id"]: r for r in db.get_agent_dashboard()}
    has_graph = bool(graph_analyzer.get_cached_summary())
    has_profile = bool(db.get_user_profile_summary())

    # Compute Automation Fullness (0-100%)
    online_agents = sum(1 for aid, *_ in AGENT_META if runs.get(aid, {}).get("status") == "ok")
    agent_pct = (online_agents / len(AGENT_META)) * 40.0
    verify_pct = min(20.0, (s["verified_active"] / max(1, s["freebies"])) * 35.0) if s["freebies"] else 10.0
    graph_pct = 20.0 if has_graph else 0.0
    profile_pct = 20.0 if has_profile else 0.0
    fullness = min(100, int(round(agent_pct + verify_pct + graph_pct + profile_pct)))

    lines = [
        "🛰 <b>24/7 Cloud Web Agents — Mission Control</b>",
        f"<b>Automation Fullness:</b> <code>{_progress_bar(fullness)}</code>",
        f"<i>Cloud Fleet: {online_agents}/5 Agents Online · Sync Every 15m · Scouts Every 2h</i>\n",
    ]

    for aid, emoji, name, cmd in AGENT_META:
        r = runs.get(aid)
        if r:
            st = "🟢 ONLINE" if r["status"] == "ok" else "🔴 ERROR"
            meta = (
                f"{st} · Saved: <b>{r['total_items']}</b> · "
                f"Last run: {r['last_scanned']}→{r['last_kept']} kept ({r['total_runs']} runs)"
            )
        else:
            meta = "🟡 STARTING (first 24/7 run queued)"
        lines.append(f"{emoji} <b>{name}</b> ({cmd})\n   {meta}")

    evo = evolution_engine.get_evolution_stats()
    lines.append(
        f"\n⚙️ <b>Core Engines:</b>\n"
        f"• 🧠 Orchestrator: <i>{_esc(orchestrator.orchestrator_status())}</i>\n"
        f"• 🧬 Self-Evolution: <b>{evo['active_strategies']}</b> active / {evo['pruned_strategies']} pruned (top reward: {evo['top_reward']})\n"
        f"• 🌐 Public Feeds: HN + GitHub + Reddit + Dev.to + LowEndBox + Jina\n"
        f"• 🔖 Bookmark Sync: <b>{s['bookmarks_total']}</b> synced (30m safe cron + 9AM IST digest)\n"
        f"• 🕸 Graphify DB Map: <b>{s['kg_entities']}</b> entities / <b>{s['kg_edges']}</b> edges\n"
        f"• 💬 Comments Enriched: <b>{s['with_comments']}</b> items"
    )

    inline_kb = {
        "inline_keyboard": [
            [
                {"text": "🤖 AI", "callback_data": "nav:agent_ai:0"},
                {"text": "☁️ VPS", "callback_data": "nav:agent_cloud:0"},
                {"text": "🛡 VPN", "callback_data": "nav:agent_vpn:0"},
            ],
            [
                {"text": "🔧 HW & IoT", "callback_data": "nav:agent_hw:0"},
                {"text": "📚 Learn", "callback_data": "nav:agent_learn:0"},
                {"text": "🏆 Grants", "callback_data": "nav:agent_grants:0"},
            ],
            [
                {"text": "✉️ Outreach Co-Pilot", "callback_data": "nav:outreach:0"},
                {"text": "🕸 Graphify Map", "callback_data": "nav:insights:0"},
            ],
        ]
    }
    _send(chat_id, "\n".join(lines), reply_markup=inline_kb)


def _send_outreach_queue(chat_id: int | str, offset: int = 0) -> None:
    """PocketRadix Outreach Co-Pilot: ready-to-send tailored drafts + 1-click Open DM deep link."""
    offset = max(0, min(offset, TOP_LIMIT - 1))
    fetch_n = min(PAGE_SIZE, max(0, TOP_LIMIT - offset))
    leads = db.list_outreach_leads(limit=fetch_n, offset=offset)
    if not leads:
        _send(
            chat_id,
            "✉️ <b>PocketRadix Outreach Queue</b>\n\nNo pending leads right now! New leads are drafted automatically every 3h cloud sweep.\n"
            "Tip: Update your project pitch anytime with <code>/setproject PocketRadix is ...</code>",
            reply_markup=_main_menu_kb(),
        )
        return

    _send(
        chat_id,
        f"✉️ <b>PocketRadix Outreach Co-Pilot</b> <i>(#{offset + 1}–#{offset + len(leads)} of Top {TOP_LIMIT})</i>\n"
        f"<i>Tap 'Open DM' to launch X with your draft pre-filled, review &amp; send yourself!</i>",
    )
    for ld in leads:
        handle = ld["handle"]
        draft = ld["draft_message"]
        dm_url = f"https://x.com/messages/compose?text={quote_plus(draft)}"
        profile_url = f"https://x.com/{handle}"
        card = (
            f"<b>@{_esc(handle)}</b> · <i>{_esc(ld.get('company_or_role') or 'Credits/Grants')}</i>\n"
            f"<b>Why:</b> {_esc(ld['reason'])}\n"
            + (f"<b>Post:</b> {_esc(ld['source_tweet_url'])}\n" if ld.get("source_tweet_url") else "")
            + f"\n<b>Ready-to-Send Draft (tap to copy):</b>\n<code>{_esc(draft)}</code>"
        )
        kb = {
            "inline_keyboard": [
                [
                    {"text": "✉️ Open DM", "url": dm_url},
                    {"text": "👤 Open Profile", "url": profile_url},
                ],
                [
                    {"text": "✅ Mark Sent", "callback_data": f"lead:sent:{handle}"},
                    {"text": "⏭ Skip", "callback_data": f"lead:skipped:{handle}"},
                ],
            ]
        }
        _send(chat_id, card, reply_markup=kb)

    nav_row = []
    if offset >= PAGE_SIZE:
        nav_row.append({"text": "⬅️ Prev", "callback_data": f"nav:outreach:{offset - PAGE_SIZE}"})
    if len(leads) == fetch_n and (offset + len(leads)) < TOP_LIMIT:
        nav_row.append({"text": "Next ➡️", "callback_data": f"nav:outreach:{offset + PAGE_SIZE}"})
    nav_row.append({"text": "🤖 Agents", "callback_data": "nav:agents:0"})
    _send(chat_id, "<i>Outreach Queue Navigation</i>", reply_markup={"inline_keyboard": [nav_row]})


def _send_insights(chat_id: int | str) -> None:
    snap = graph_analyzer.get_cached_snapshot()
    if not snap or not snap.get("god_nodes"):
        snap = graph_analyzer.build_graph_analysis(export_local=False)
    gods = snap.get("god_nodes") or []
    comms = snap.get("communities") or []
    bridges = snap.get("bridges") or []
    profile = db.get_user_profile_summary()

    lines = ["🕸 <b>Graphify Database Intelligence</b>\n"]
    if gods:
        lines.append("<b>👑 God Nodes (Top Hubs):</b>")
        lines.extend(
            f"  • {_esc(g['name'])} (<code>{_esc(g['type'])}</code>, {g['degree']} links)"
            for g in gods[:7]
        )
    if comms:
        lines.append("\n<b>🧩 Topic Clusters:</b>")
        lines.extend(
            f"  • Cluster {c['id']} ({c['size']}): {_esc(', '.join(c['top_entities'][:5]))}"
            for c in comms[:5]
        )
    if bridges:
        lines.append("\n<b>🌉 Cross-Domain Bridges:</b>")
        lines.extend(
            f"  • {_esc(b['name'])} — connects {b['connects_communities']} clusters"
            for b in bridges[:4]
        )
    if profile:
        lines.append(f"\n<b>🎯 Your Learned Profile:</b>\n{_esc(profile)}")

    _send(chat_id, "\n".join(lines), reply_markup=_main_menu_kb())


def _send_stats(chat_id: int | str) -> None:
    import jarvis_fast

    s = db.get_stats()
    tel = jarvis_fast.get_fleet_telemetry()
    lat = tel.get("avg_latency_ms") or {}
    lat_parts = [f"{k}:{v}ms" for k, v in lat.items()]
    lat_line = " · ".join(lat_parts) if lat_parts else "warming up"
    saved_kb = tel["saved_chars"] / 1024.0
    _send(
        chat_id,
        f"📊 <b>Jarvis RAG + 4-Tier Fleet Telemetry</b>\n\n"
        f"• <b>Total items:</b> {s['total']}\n"
        f"  ├ ⚡ Home Timeline: {s.get('home_timeline', 0)} · 🔖 Bookmarks: {s['bookmarks_total']}\n"
        f"  ├ 🤖 AI Agent: {s['agent_ai']} · ☁️ VPS: {s['agent_cloud']}\n"
        f"  ├ 🛡 VPN: {s['agent_vpn']} · 🔧 HW/IoT: {s['agent_hw']}\n"
        f"  └ 📚 Learn: {s['agent_learn']} · 🏆 Grants: {s['agent_grants']}\n"
        f"• <b>Pending freebies:</b> {s['pending']} (🟢 Live: {s['verified_active']} | 🔴 Expired: {s['expired']})\n"
        f"• <b>Knowledge Graph:</b> {s['kg_entities']} entities, {s['kg_edges']} edges\n\n"
        f"⚡ <b>agy-fast Requesty &amp; Latency Guard (Today UTC):</b>\n"
        f"• 🧠 Nemotron-3-Ultra Budget: <b>{tel['requesty_used']}/{tel['requesty_cap']}</b> (org limit 200/day) · NIM: <b>{tel.get('nim_calls', 0)}</b>\n"
        f"• 🚀 Offloaded to Groq/CF/Gemini: <b>{tel['groq_calls']}</b> Groq · <b>{tel['cf_calls']}</b> CF · <b>{tel.get('gemini_calls', 0)}</b> Gemini\n"
        f"• ⚡ Instant Cache Hits (0 API): <b>{tel['cache_hits']}</b> · Compressed: <b>{saved_kb:.1f} KB</b>\n"
        f"• ⏱ Avg Live Latency: <code>{_esc(lat_line)}</code>",
        reply_markup=_main_menu_kb(),
    )


def _trigger_github_sync() -> tuple[bool, str]:
    if not GITHUB_REPO or not GITHUB_PAT:
        return False, "Cloud auto-sync runs automatically every 15 min on GitHub Actions! (Add GITHUB_REPO + GITHUB_PAT in Vercel env for instant /sync.)"
    url = f"https://api.github.com/repos/{GITHUB_REPO}/actions/workflows/sync.yml/dispatches"
    with httpx.Client(timeout=10.0) as client:
        resp = client.post(
            url,
            headers={"Authorization": f"Bearer {GITHUB_PAT}", "Accept": "application/vnd.github+json"},
            json={"ref": "main", "inputs": {"mode": "sync"}},
        )
    if resp.status_code in (200, 201, 204):
        return True, "Triggered GitHub Actions cloud sync! New freebies will arrive here in ~20s."
    return False, f"GitHub dispatch failed ({resp.status_code}): {resp.text[:160]}"


def _send_search_hub(chat_id: int | str) -> None:
    mode = db.get_search_mode()
    labels = {
        "ai": "🧠 AI Prompt (All Sources + KG)",
        "bm": "🔖 My Bookmarks Only (Exclusive)",
        "db": "🗄 Database Search (Instant SQL + Filters)",
        "web": "🌐 Google-Style Web + Index Search",
    }
    msg = (
        f"🔎 <b>4-Mode Search Engine</b>\n"
        f"<b>Active Mode:</b> <i>{labels[mode]}</i>\n\n"
        f"Tap a mode below so any message you type uses it, or use direct commands anytime:\n\n"
        f"• <b>🔖 My Bookmarks Only:</b> <code>/bm deepseek credits</code>\n"
        f"• <b>🧠 AI Prompt (All):</b> <code>/ask what free GPU credits do I have?</code>\n"
        f"• <b>🗄 Database SQL:</b> <code>/db gemini live:active min:8</code>\n"
        f"• <b>🌐 Web Index:</b> <code>/web free GPU credits for students 2026</code>"
    )
    kb = {
        "inline_keyboard": [
            [
                {"text": ("✅ " if mode == "bm" else "") + "🔖 My Bookmarks", "callback_data": "smode:bm"},
                {"text": ("✅ " if mode == "ai" else "") + "🧠 AI (All)", "callback_data": "smode:ai"},
            ],
            [
                {"text": ("✅ " if mode == "db" else "") + "🗄 Database SQL", "callback_data": "smode:db"},
                {"text": ("✅ " if mode == "web" else "") + "🌐 Web Index", "callback_data": "smode:web"},
            ],
        ]
    }
    _send(chat_id, msg, reply_markup=kb)


def _send_my_bookmarks_hub(chat_id: int | str, offset: int = 0) -> None:
    """Dedicated My Bookmarks section: browse own bookmarks + 1-tap exclusive search mode."""
    items = db.list_my_bookmarks(limit=PAGE_SIZE, offset=offset)
    s = db.get_stats()
    if not items:
        _send(chat_id, "🔖 <b>My X Bookmarks</b>\n\nNo bookmarks synced yet.", reply_markup=_main_menu_kb())
        return
    _send(
        chat_id,
        f"🔖 <b>My X Bookmarks</b> <i>({s['bookmarks_total']} synced · showing #{offset + 1}–#{offset + len(items)})</i>\n"
        f"<i>Search ONLY your bookmarks:</i> <code>/bm &lt;query&gt;</code>",
        reply_markup={
            "inline_keyboard": [
                [{"text": "🔎 Lock Search to My Bookmarks Only", "callback_data": "smode:bm"}]
            ]
        },
    )
    for item in items:
        card_text, card_kb = _format_item_card(item)
        _send(chat_id, card_text, reply_markup=card_kb)

    nav_row = []
    if offset >= PAGE_SIZE:
        nav_row.append({"text": "⬅️ Prev", "callback_data": f"nav:bookmarks:{offset - PAGE_SIZE}"})
    if len(items) == PAGE_SIZE:
        nav_row.append({"text": "Next ➡️", "callback_data": f"nav:bookmarks:{offset + PAGE_SIZE}"})
    nav_row.append({"text": "🔎 Search Bookmarks", "callback_data": "smode:bm"})
    _send(chat_id, "<i>My Bookmarks Navigation</i>", reply_markup={"inline_keyboard": [nav_row]})


def _run_ai_search(
    chat_id: int | str,
    query: str,
    only_bookmarks: bool = False,
    speak: bool = False,
    deep: bool = False,
) -> None:
    import jarvis_fast

    history = jarvis_fast.get_recent_chat(chat_id, limit=6)
    answer, _ = search_engine.ai_prompt_search(
        query, only_bookmarks=only_bookmarks, deep=deep, chat_history=history
    )
    jarvis_fast.append_chat_turn(chat_id, "user", query)
    jarvis_fast.append_chat_turn(chat_id, "assistant", answer)
    if deep:
        prefix = "🧠 <b>Chief Orchestrator Deep Synthesis (Gemini 3.8 Flash)</b>\n\n"
    elif only_bookmarks:
        prefix = "🔖 <b>My Bookmarks Search</b>\n\n"
    else:
        prefix = ""
    full_html = prefix + _format_llm_html(answer)
    _send(
        chat_id,
        full_html,
        parse_mode="HTML",
        reply_markup={"inline_keyboard": [[{"text": "🔎 Switch Search Mode", "callback_data": "nav:search:0"}, {"text": "🔖 My Bookmarks", "callback_data": "nav:bookmarks:0"}]]},
    )
    if speak:
        voice_engine.send_jarvis_audio(chat_id, full_html)


def _run_db_search(chat_id: int | str, query: str) -> None:
    rows, parsed = search_engine.traditional_db_search(query, limit=PAGE_SIZE, offset=0)
    active_filters = [f"{k}:{v}" for k, v in parsed.items() if k != "text_query" and v is not None]
    f_note = f" <i>({' '.join(active_filters)})</i>" if active_filters else ""
    if not rows:
        _send(
            chat_id,
            f"🗄 <b>Database Search:</b> <code>{_esc(query)}</code>{f_note}\n\nNo exact DB matches found. Try <code>/ask {_esc(query)}</code> or <code>/web {_esc(query)}</code>!",
            reply_markup={"inline_keyboard": [[{"text": "🔎 Search Modes", "callback_data": "nav:search:0"}]]},
        )
        return
    _send(chat_id, f"🗄 <b>Database Results for</b> <code>{_esc(query)}</code>{f_note} <i>(Top {len(rows)} exact matches, 0 LLM tokens)</i>")
    for item in rows:
        card_text, card_kb = _format_item_card(item)
        _send(chat_id, card_text, reply_markup=card_kb)


def _run_web_search(chat_id: int | str, query: str, speak: bool = False) -> None:
    res = asyncio.run(search_engine.google_style_search(query, limit=8, save_to_rag=True))
    briefing = res.get("briefing") or ""
    engine = res.get("engine") or "3-Agent Live Swarm"
    saved = int(res.get("saved_to_rag") or 0)
    if not briefing:
        _send(chat_id, f"My apologies, Sir — I found no live matches for <code>{_esc(query)}</code>.")
        return
    saved_note = f" · 💾 Saved {saved} new discoveries to your RAG" if saved else ""
    header = f"<i>🛰 {_esc(engine)}{saved_note}</i>\n\n"
    full_html = header + _format_llm_html(briefing)
    _send(
        chat_id,
        full_html,
        parse_mode="HTML",
        reply_markup={"inline_keyboard": [[{"text": "🔎 Switch Search Mode", "callback_data": "nav:search:0"}, {"text": "🔖 My Bookmarks", "callback_data": "nav:bookmarks:0"}]]},
    )
    if speak:
        voice_engine.send_jarvis_audio(chat_id, briefing)


def handle_update(update: dict[str, Any]) -> None:
    cb = update.get("callback_query")
    if cb:
        chat_id = (cb.get("message") or {}).get("chat", {}).get("id")
        msg_id = (cb.get("message") or {}).get("message_id")
        data = cb.get("data", "")
        _tg_call("answerCallbackQuery", {"callback_query_id": cb["id"]})
        if not chat_id or not _is_authorized(chat_id):
            return

        parts = data.split(":", 2)
        if len(parts) == 2 and parts[0] == "smode":
            new_mode = db.set_search_mode(parts[1])
            labels = {
                "ai": "🧠 AI Prompt (All Sources)",
                "bm": "🔖 My Bookmarks Only (Exclusive)",
                "db": "🗄 Database SQL",
                "web": "🌐 Google-Style Web",
            }
            _send(
                chat_id,
                f"✅ Default search mode switched to <b>{labels[new_mode]}</b>.\nJust type any query now!",
                reply_markup=_main_menu_kb(),
            )
            return

        if len(parts) == 3 and parts[0] == "nav":
            _, view, off_str = parts
            offset = int(off_str) if off_str.isdigit() else 0
            if view == "menu":
                _send(chat_id, "⚡ <b>Jarvis — 6-Agent Cloud Command Center</b>", reply_markup=_main_menu_kb())
            elif view == "search":
                _send_search_hub(chat_id)
            elif view == "bookmarks":
                _send_my_bookmarks_hub(chat_id, offset)
            elif view == "agents":
                _send_agents_dashboard(chat_id)
            elif view == "outreach":
                _send_outreach_queue(chat_id, offset)
            elif view in ("foryou", "todo", "deals", "intel", "agent_ai", "agent_cloud", "agent_vpn", "agent_hw", "agent_learn", "agent_grants"):
                _send_paginated_list(chat_id, view, offset)
            elif view == "insights":
                _send_insights(chat_id)
            elif view == "stats":
                _send_stats(chat_id)
            elif view == "remind":
                pending = db.list_pending_freebies(limit=TOP_LIMIT)
                digest = ai_engine.build_reminder_digest(
                    pending,
                    graph_summary=graph_analyzer.get_cached_summary(),
                    profile_summary=db.get_user_profile_summary(),
                )
                _send(chat_id, _format_llm_html(digest), parse_mode="HTML", reply_markup=_main_menu_kb())
            elif view == "sync":
                _, status_msg = _trigger_github_sync()
                _send(chat_id, f"🔄 {_esc(status_msg)}", reply_markup=_main_menu_kb())
            return

        if len(parts) == 3 and parts[0] == "lead":
            _, new_status, handle = parts
            updated = db.set_outreach_status(handle, new_status)
            if updated and msg_id:
                label = "✅ Marked SENT" if new_status == "sent" else "⏭ Skipped"
                _tg_call(
                    "editMessageText",
                    {
                        "chat_id": chat_id,
                        "message_id": msg_id,
                        "text": f"{label}: @{handle} ({updated.get('company_or_role') or ''})",
                        "disable_web_page_preview": True,
                    },
                )
            return

        if len(parts) == 3 and parts[0] == "status":
            _, new_status, tweet_id = parts
            updated = db.set_task_status(tweet_id, new_status)
            if updated and msg_id:
                label = "✅ Marked DONE (boosted your interest profile!)" if new_status == "done" else "🚫 Ignored (down-ranked similar deals)"
                _tg_call(
                    "editMessageText",
                    {
                        "chat_id": chat_id,
                        "message_id": msg_id,
                        "text": f"{label}\n{updated.get('offer_title') or tweet_id}\n{updated['tweet_url']}",
                        "disable_web_page_preview": True,
                    },
                )
                try:
                    profile_engine.rebuild_user_profile([])
                except Exception:
                    pass
        elif len(parts) == 2 and parts[0] == "verify":
            tweet_id = parts[1]
            bm = db.get_bookmark(tweet_id)
            if bm and msg_id:
                verified = asyncio.run(browser_inspector.verify_bookmark_offer(bm))
                if verified:
                    txt = (
                        f"🔍 Live Status: {_live_badge(verified['live_status'])}\n"
                        f"{verified.get('offer_title') or tweet_id}\n"
                        f"Deadline: {verified.get('deadline') or 'None'}\n"
                        f"{verified['tweet_url']}"
                    )
                else:
                    txt = f"⚠️ Could not verify offer page for {bm['tweet_url']}"
                _tg_call(
                    "editMessageText",
                    {"chat_id": chat_id, "message_id": msg_id, "text": txt, "disable_web_page_preview": True},
                )
        return

    msg = update.get("message") or update.get("edited_message")
    if not msg:
        return

    chat_id = msg["chat"]["id"]

    # Handle incoming Telegram voice notes (Zero-Friction Voice Command Dispatcher!)
    voice_obj = msg.get("voice") or msg.get("audio")
    if voice_obj and not msg.get("text"):
        if not _is_authorized(chat_id):
            return
        try:
            heard = voice_engine.transcribe_telegram_voice(voice_obj["file_id"])
            if not heard:
                _send(chat_id, "My apologies, Sir — I couldn't catch that.")
                return
            low = heard.lower().strip()

            # Direct voice-to-action execution (no extra confirmation prompt needed)
            if any(k in low for k in ("sync now", "run sync", "sync bookmarks", "refresh bookmarks")):
                _, status_msg = _trigger_github_sync()
                _send(chat_id, f"🔄 {_esc(status_msg)}", reply_markup=_main_menu_kb())
                voice_engine.send_jarvis_audio(chat_id, f"Right away, Sir. {status_msg}")
            elif any(k in low for k in ("digest", "remind me", "reminders", "what should i claim")):
                pending = db.list_pending_freebies(limit=TOP_LIMIT)
                digest = ai_engine.build_reminder_digest(
                    pending,
                    graph_summary=graph_analyzer.get_cached_summary(),
                    profile_summary=db.get_user_profile_summary(),
                )
                _send(chat_id, _format_llm_html(digest), parse_mode="HTML", reply_markup=_main_menu_kb())
                voice_engine.send_jarvis_audio(chat_id, digest)
            elif any(k in low for k in ("mission control", "agent status", "show agents", "check agents")):
                _send_agents_dashboard(chat_id)
            elif any(k in low for k in ("outreach", "pocketradix", "pocket radix", "leads")):
                _send_outreach_queue(chat_id, 0)
            elif any(k in low for k in ("hackathon", "grants", "research grant")):
                _send_paginated_list(chat_id, "agent_grants", 0)
            elif any(k in low for k in ("vps", "cloud deal", "hosting deal")):
                _send_paginated_list(chat_id, "agent_cloud", 0)
            elif "vpn" in low:
                _send_paginated_list(chat_id, "agent_vpn", 0)
            elif any(k in low for k in ("hardware", "iot", "esp32", "robotics")):
                _send_paginated_list(chat_id, "agent_hw", 0)
            elif any(k in low for k in ("courses", "learning", "fellowship")):
                _send_paginated_list(chat_id, "agent_learn", 0)
            elif any(k in low for k in ("graphify", "insights", "god nodes")):
                _send_insights(chat_id)
            elif any(k in low for k in ("stats", "how many bookmarks")):
                _send_stats(chat_id)
            elif any(k in low for k in ("self improvement", "evolve", "architecture report")):
                tuning = self_architect.get_tuning()
                if tuning.get("last_report"):
                    _send(chat_id, tuning["last_report"], parse_mode="HTML", reply_markup=_main_menu_kb())
            elif any(k in low for k in ("show my bookmarks", "open bookmarks")):
                _send_my_bookmarks_hub(chat_id, 0)
            elif any(k in low for k in ("for you", "top picks", "top freebies")):
                _send_paginated_list(chat_id, "foryou", 0)
            elif any(k in low for k in ("search the web", "on the web", "online", "internet")):
                _run_web_search(chat_id, heard, speak=True)
            elif "bookmark" in low:
                _run_ai_search(chat_id, heard, only_bookmarks=True, speak=True)
            else:
                mode = db.get_search_mode()
                if mode == "web":
                    _run_web_search(chat_id, heard, speak=True)
                elif mode == "bm":
                    _run_ai_search(chat_id, heard, only_bookmarks=True, speak=True)
                else:
                    _run_ai_search(chat_id, heard, only_bookmarks=False, speak=True)
        except Exception as exc:
            _send(chat_id, f"⚠️ Voice processing failed, Sir: <code>{_esc(str(exc)[:180])}</code>")
        return

    # Handle incoming Photos / Screenshots (Cloudflare 24B Vision -> Jarvis RAG / Web Search!)
    photos = msg.get("photo")
    if photos and not msg.get("text"):
        if not _is_authorized(chat_id):
            return
        caption = (msg.get("caption") or "").strip()
        try:
            img_bytes, _ = media_engine.download_telegram_file(photos[-1]["file_id"])
            vis = media_engine.analyze_image(img_bytes, caption=caption)
            media_engine.save_upload_to_rag(
                caption or f"Screenshot: {vis['search_query'][:60]}",
                vis["summary"],
                kind="image",
            )
            full_q = f"{caption} — Image shows: {vis['summary']}" if caption else f"Based on this image ({vis['summary']}), find the best matching bookmarks, freebies, or tools."
            low = caption.lower()
            if any(k in low for k in ("web", "online", "internet")):
                _run_web_search(chat_id, vis["search_query"], speak=False)
            elif "bookmark" in low:
                _run_ai_search(chat_id, full_q, only_bookmarks=True, speak=False)
            else:
                _run_ai_search(chat_id, full_q, only_bookmarks=False, speak=False)
        except Exception as exc:
            _send(chat_id, f"⚠️ Image analysis failed, Sir: <code>{_esc(str(exc)[:180])}</code>")
        return

    # Handle incoming Documents (PDF, TXT, MD, CSV, JSON, code -> Save to RAG + Jarvis Search!)
    doc = msg.get("document")
    if doc and not msg.get("text"):
        if not _is_authorized(chat_id):
            return
        caption = (msg.get("caption") or "").strip()
        filename = doc.get("file_name") or "document.txt"
        try:
            doc_bytes, _ = media_engine.download_telegram_file(doc["file_id"])
            extracted = media_engine.extract_document_text(doc_bytes, filename)
            if not extracted:
                _send(chat_id, f"My apologies, Sir — I couldn't extract readable text from <code>{_esc(filename)}</code>.")
                return
            media_engine.save_upload_to_rag(filename, extracted, kind="document")
            q_for_search = caption or extracted[:220]
            prompt = (
                f"Vijay uploaded '{filename}'. User request: '{caption or 'Summarize key points and find related bookmarks, freebies, or tools in my vault'}'.\n"
                f"Document excerpt:\n{extracted[:1800]}"
            )
            low = caption.lower()
            if any(k in low for k in ("web", "online", "internet")):
                _run_web_search(chat_id, q_for_search, speak=False)
            elif "bookmark" in low:
                _run_ai_search(chat_id, prompt, only_bookmarks=True, speak=False)
            else:
                _run_ai_search(chat_id, prompt, only_bookmarks=False, speak=False)
        except Exception as exc:
            _send(chat_id, f"⚠️ Document reading failed, Sir: <code>{_esc(str(exc)[:180])}</code>")
        return

    if not msg.get("text"):
        return

    text = msg["text"].strip()

    if text.startswith("/start") or text.startswith("/menu") or text == "🏠 Menu":
        _send(
            chat_id,
            f"⚡ <b>Vijay's 24/7 Bookmark & Cloud Scouts Command Center</b>\n\n"
            f"Your permanent button bar is docked below — tap any button or type <b>any question</b> for Exa-style neural + Knowledge Graph search!",
            reply_markup=_persistent_keyboard(),
        )
        return

    if not _is_authorized(chat_id):
        return

    if text.startswith("/stats") or text == "📊 Stats":
        _send_stats(chat_id)
    elif text.startswith("/agents") or text == "🤖 Agents":
        _send_agents_dashboard(chat_id)
    elif text.startswith("/foryou") or text == "🎯 For You":
        _send_paginated_list(chat_id, "foryou", 0)
    elif text.startswith("/todo") or text == "🎁 Freebies":
        _send_paginated_list(chat_id, "todo", 0)
    elif text.startswith("/ai") or text == "🤖 AI":
        _send_paginated_list(chat_id, "agent_ai", 0)
    elif text.startswith("/vps") or text == "☁️ VPS":
        _send_paginated_list(chat_id, "agent_cloud", 0)
    elif text.startswith("/vpn") or text == "🛡 VPN":
        _send_paginated_list(chat_id, "agent_vpn", 0)
    elif text.startswith("/hw") or text == "🔧 HW & IoT":
        _send_paginated_list(chat_id, "agent_hw", 0)
    elif text.startswith("/learn") or text == "📚 Learn":
        _send_paginated_list(chat_id, "agent_learn", 0)
    elif text.startswith("/grants") or text == "🏆 Grants":
        _send_paginated_list(chat_id, "agent_grants", 0)
    elif text.startswith("/outreach") or text == "✉️ Outreach":
        _send_outreach_queue(chat_id, 0)
    elif text.startswith("/setproject"):
        pitch = text[len("/setproject") :].strip()
        if not pitch:
            _send(chat_id, f"Current pitch:\n<code>{_esc(db.get_project_pitch())}</code>\n\nUpdate with: <code>/setproject PocketRadix is ...</code>")
        else:
            db.set_project_pitch(pitch)
            _send(chat_id, f"✅ Updated PocketRadix pitch! Future outreach drafts will use:\n<code>{_esc(pitch)}</code>")
    elif text.startswith("/radar"):
        rs = account_registry.get_registry_stats()
        top_lines = "\n".join(
            f"  • <b>@{_esc(a['handle'])}</b> [{a['tier']}-Tier · {a['score']}/10 · {a['freebie_posts']} freebies]"
            for a in rs["top_accounts"][:8]
        ) or "  <i>Bootstrapping accounts...</i>"
        _send(
            chat_id,
            f"📡 <b>Read-Only High-Signal Account Radar</b>\n"
            f"<b>Registry Progress:</b> <code>{_progress_bar(int(min(100, rs['total'] / max(1, rs['target']) * 100)))}</code> ({rs['total']}/{rs['target']})\n"
            f"• S-Tier: <b>{rs['s_tier']}</b> | A-Tier: <b>{rs['a_tier']}</b> | B-Tier: <b>{rs['b_tier']}</b> | Muted Bait: <b>{rs['muted']}</b>\n\n"
            f"<b>🏆 Top Monitored Accounts:</b>\n{top_lines}",
            reply_markup=_main_menu_kb(),
        )
    elif text.startswith("/windows"):
        args_str = text[len("/windows") :].strip()
        if args_str:
            updated_w = calm_notifier.set_calm_windows(args_str.split())
            _send(
                chat_id,
                f"✅ Calm notification windows updated (IST): <b>{', '.join(updated_w)}</b>\n"
                f"<i>Zero buzzing outside these windows—except max 1/hr 🚨 Flash Alerts for fast-expiring verified SKUs!</i>",
                reply_markup=_main_menu_kb(),
            )
        else:
            cfg = calm_notifier.get_calm_settings()
            _send(
                chat_id,
                f"🧘 <b>One-Man-Army Calm + Dynamic Flash Engine (IST)</b>\n\n"
                f"• <b>🌙 Overnight Shift (12:00 AM – 7:00 AM IST):</b> All 6 cloud agents keep hunting &amp; fact-checking 24/7 silently → <b>Sharp 7:00 AM IST Overnight Report</b> (by domain, quality, deadline &amp; reply verification!)\n"
                f"• <b>⚡ Active Hours (7:00 AM – 12:00 AM IST):</b> Up to <b>5 worthwhile deals/hr</b> (auto-unlocks during 8.5+/10 surges!)\n"
                f"• <b>🏆 Ranking:</b> Priority #1 = Deal Quality (70%) → Priority #2 = Nearest Deadline (30%)\n"
                f"• <b>🚫 Auto-Excluded:</b> Paid Claude/OpenAI subscription-only offers, engagement bait &amp; patched SKUs\n"
                f"• <b>☀️ Daytime Calm Windows:</b> <code>{', '.join(cfg['calm_windows'])}</code>\n\n"
                f"Customize windows: <code>/windows 07:00 14:00 20:00</code>",
                reply_markup=_main_menu_kb(),
            )
    elif text.startswith("/evolve"):
        tuning = self_architect.get_tuning()
        if tuning.get("last_report"):
            _send(chat_id, tuning["last_report"], parse_mode="HTML", reply_markup=_main_menu_kb())
        else:
            _send(chat_id, "🧬 Self-Architect is scheduled every Sunday 10:00 AM IST. No report yet!", reply_markup=_main_menu_kb())
    elif text.startswith("/watch"):
        handle = text[len("/watch") :].strip()
        if not handle:
            cur = db.list_watchlist_handles()
            wl = ", ".join(f"@{r['handle']}" for r in cur) if cur else "None yet"
            _send(chat_id, f"👀 <b>Freebie Watchlist:</b> {_esc(wl)}\n\nAdd one: <code>/watch @handle</code>")
        else:
            clean = db.add_watchlist_handle(handle)
            _send(chat_id, f"✅ Added <b>@{_esc(clean)}</b> to your freebie-poster watchlist!")
    elif text.startswith("/deals") or text == "🔥 Deals":
        _send_paginated_list(chat_id, "deals", 0)
    elif text.startswith("/intel") or text == "🧠 Intel":
        _send_paginated_list(chat_id, "intel", 0)
    elif text.startswith("/insights") or text == "🕸 Graphify":
        _send_insights(chat_id)
    elif text.startswith("/graph"):
        topic = text[len("/graph") :].strip()
        if not topic:
            _send(chat_id, "Usage: <code>/graph &lt;topic&gt;</code> (e.g. <code>/graph google</code>, <code>/graph gpu</code>)")
            return
        rows = db.query_knowledge_graph(topic, limit=10)
        if not rows:
            _send(chat_id, f"No Knowledge Graph edges found for <b>{_esc(topic)}</b>.")
            return
        lines = [f"🕸 <b>Knowledge Graph for '{_esc(topic)}'</b>\n"]
        for r in rows:
            lines.append(
                f"• <code>{_esc(r['relation'])} → {_esc(r['entity'])}</code>\n"
                f"  <b>{_esc(r.get('offer_title') or r['tweet_id'])}</b> ({_live_badge(r['live_status'])})\n"
                f"  {_esc(r['tweet_url'])}"
            )
        _send(chat_id, "\n\n".join(lines), reply_markup=_main_menu_kb())
    elif text.startswith("/remind") or text == "📋 Digest":
        pending = db.list_pending_freebies(limit=TOP_LIMIT)
        digest = ai_engine.build_reminder_digest(
            pending,
            graph_summary=graph_analyzer.get_cached_summary(),
            profile_summary=db.get_user_profile_summary(),
        )
        _send(chat_id, _format_llm_html(digest), parse_mode="HTML", reply_markup=_main_menu_kb())
    elif text.startswith("/sync") or text == "🔄 Sync":
        _, status_msg = _trigger_github_sync()
        _send(chat_id, f"🔄 {_esc(status_msg)}", reply_markup=_main_menu_kb())
    elif text.startswith("/bookmarks") or text == "🔖 Bookmarks":
        _send_my_bookmarks_hub(chat_id, 0)
    elif text.startswith("/bm"):
        q = text[len("/bm") :].strip()
        if not q:
            _send(chat_id, "Usage: <code>/bm deepseek credits</code> — searches ONLY your own X bookmarks!")
        else:
            _run_ai_search(chat_id, q, only_bookmarks=True)
    elif text.startswith("/search") or text == "🔎 Search":
        q = text[len("/search") :].strip() if text.startswith("/search") else ""
        if not q:
            _send_search_hub(chat_id)
        else:
            mode = db.get_search_mode()
            if mode == "db":
                _run_db_search(chat_id, q)
            elif mode == "web":
                _run_web_search(chat_id, q)
            elif mode == "bm":
                _run_ai_search(chat_id, q, only_bookmarks=True)
            else:
                _run_ai_search(chat_id, q, only_bookmarks=False)
    elif text.startswith("/speak"):
        q = text[len("/speak") :].strip()
        if not q:
            _send(chat_id, "Usage: <code>/speak what free GPU credits should I claim first?</code> (or just send a voice note!)")
        else:
            _run_ai_search(chat_id, q, only_bookmarks=False, speak=True)
    elif text.startswith("/deep"):
        q = text[len("/deep") :].strip()
        if not q:
            _send(
                chat_id,
                "Usage: <code>/deep compare all free GPU &amp; cloud credits I can stack this week</code>\n"
                "<i>Runs 1 packed request on Chief Orchestrator (Nemotron-3-Ultra 550B, 1M ctx) with agy-fast compression.</i>",
            )
        else:
            _run_ai_search(chat_id, q, only_bookmarks=False, deep=True)
    elif text.startswith("/budget"):
        _send_stats(chat_id)
    elif text.startswith("/ask"):
        q = text[len("/ask") :].strip()
        if not q:
            _send(chat_id, "Usage: <code>/ask what free GPU or Claude credits do I have?</code>")
        else:
            _run_ai_search(chat_id, q, only_bookmarks=False)
    elif text.startswith("/db"):
        q = text[len("/db") :].strip()
        if not q:
            _send(chat_id, "Usage: <code>/db gemini live:active min:8</code>\nFilters: <code>cat:vps</code> <code>status:todo</code> <code>live:active</code> <code>source:bookmark</code> <code>by:@user</code> <code>min:8</code>")
        else:
            _run_db_search(chat_id, q)
    elif text.startswith("/web"):
        q = text[len("/web") :].strip()
        if not q:
            _send(chat_id, "Usage: <code>/web free AI API credits 2026</code>")
        else:
            _run_web_search(chat_id, q)
    else:
        mode = db.get_search_mode()
        if mode == "db":
            _run_db_search(chat_id, text)
        elif mode == "web":
            _run_web_search(chat_id, text)
        elif mode == "bm":
            _run_ai_search(chat_id, text, only_bookmarks=True)
        else:
            _run_ai_search(chat_id, text, only_bookmarks=False)


class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        # Dynamic One-Man-Army SWE Flash + Calm Window dispatcher via Cloudflare 30-min cron
        if "cron=nudge" in (self.path or "") and settings.TELEGRAM_CHAT_ID:
            decision = calm_notifier.decide_notification()
            act = decision["action"]
            if act == "overnight_7am":
                _send(
                    settings.TELEGRAM_CHAT_ID,
                    decision["report_html"],
                    parse_mode="HTML",
                    reply_markup=_main_menu_kb(),
                )
                body = json.dumps({"ok": True, "action": act, "kept": decision["kept"]}).encode("utf-8")
            elif act == "flash_batch":
                items = decision["items"]
                hot = ", ".join(f"{k}:{v}" for k, v in (decision.get("hot_sources") or {}).items())
                src_line = f" <i>(Hot sources: {_esc(hot)})</i>" if hot else ""
                _send(
                    settings.TELEGRAM_CHAT_ID,
                    f"⚡ <b>Jarvis Worthwhile Deals ({len(items)} verified · {decision['ist']} IST)</b>{src_line}",
                )
                for item in items:
                    card_text, card_kb = _format_item_card(item)
                    rank_tag = f"<i>Deal Score {item['_deal_rank']:.1f}/10</i>\n"
                    _send(settings.TELEGRAM_CHAT_ID, rank_tag + card_text, reply_markup=card_kb)
                body = json.dumps({"ok": True, "action": act, "sent": len(items)}).encode("utf-8")
            elif act == "calm_window":
                _send(
                    settings.TELEGRAM_CHAT_ID,
                    f"☀️ <b>Jarvis Calm Window Briefing ({decision['ist']} IST):</b>\n\n{_format_llm_html(decision['digest'])}",
                    parse_mode="HTML",
                    reply_markup=_main_menu_kb(),
                )
                body = json.dumps({"ok": True, "action": act, "window": decision["window"], "count": decision["count"]}).encode("utf-8")
            else:
                body = json.dumps({"ok": True, "action": act, "ist": decision.get("ist")}).encode("utf-8")
        else:
            body = json.dumps({"ok": True, "service": "twitter-bookmark-rag"}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if WEBHOOK_SECRET:
            got = self.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
            if got != WEBHOOK_SECRET:
                self.send_response(403)
                self.end_headers()
                return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        update: dict[str, Any] = {}
        try:
            update = json.loads(raw.decode("utf-8"))
            handle_update(update)
        except Exception as exc:
            print(f"[webhook] error: {exc}", file=sys.stderr)
            try:
                msg_obj = update.get("message") or (update.get("callback_query") or {}).get("message") or {}
                err_chat = (msg_obj.get("chat") or {}).get("id")
                if err_chat and _is_authorized(err_chat):
                    _send(
                        err_chat,
                        f"⚠️ Hit a temporary snag while answering that, Sir: <code>{_esc(str(exc)[:140])}</code>. Try again in a moment.",
                    )
            except Exception:
                pass

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')
