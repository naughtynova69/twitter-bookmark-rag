from __future__ import annotations

import asyncio
import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

import httpx

# Ensure project root modules (config, db, ai_engine, browser_inspector) are importable on Vercel
ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import ai_engine
import browser_inspector
import db
from config import settings

TG_API = f"https://api.telegram.org/bot{settings.TELEGRAM_BOT_TOKEN}"
WEBHOOK_SECRET = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()
GITHUB_REPO = os.getenv("GITHUB_REPO", "").strip()  # e.g. "vijay/twitter-bookmark-rag"
GITHUB_PAT = os.getenv("GITHUB_PAT", "").strip()


def _tg_call(method: str, payload: dict[str, Any]) -> None:
    if not settings.TELEGRAM_BOT_TOKEN:
        return
    with httpx.Client(timeout=15.0) as client:
        client.post(f"{TG_API}/{method}", json=payload)


def _send(chat_id: int | str, text: str, reply_markup: dict[str, Any] | None = None, parse_mode: str | None = None) -> None:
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


def _trigger_github_sync() -> tuple[bool, str]:
    if not GITHUB_REPO or not GITHUB_PAT:
        return False, "Set GITHUB_REPO (user/repo) and GITHUB_PAT in Vercel env to trigger on-demand cloud sync."
    url = f"https://api.github.com/repos/{GITHUB_REPO}/actions/workflows/sync.yml/dispatches"
    with httpx.Client(timeout=10.0) as client:
        resp = client.post(
            url,
            headers={
                "Authorization": f"Bearer {GITHUB_PAT}",
                "Accept": "application/vnd.github+json",
            },
            json={"ref": "main", "inputs": {"mode": "sync"}},
        )
    if resp.status_code in (200, 201, 204):
        return True, "Triggered GitHub Actions cloud sync! New freebies will arrive here in ~20s."
    return False, f"GitHub dispatch failed ({resp.status_code}): {resp.text[:160]}"


def handle_update(update: dict[str, Any]) -> None:
    # 1. Inline button callbacks (Done / Ignore / Re-check)
    cb = update.get("callback_query")
    if cb:
        chat_id = (cb.get("message") or {}).get("chat", {}).get("id")
        msg_id = (cb.get("message") or {}).get("message_id")
        data = cb.get("data", "")
        _tg_call("answerCallbackQuery", {"callback_query_id": cb["id"]})
        if not chat_id or not _is_authorized(chat_id):
            return

        parts = data.split(":", 2)
        if len(parts) == 3 and parts[0] == "status":
            _, new_status, tweet_id = parts
            updated = db.set_task_status(tweet_id, new_status)
            if updated and msg_id:
                label = "✅ Marked DONE" if new_status == "done" else "🚫 Ignored"
                _tg_call(
                    "editMessageText",
                    {
                        "chat_id": chat_id,
                        "message_id": msg_id,
                        "text": f"{label}: {updated.get('offer_title') or tweet_id}\n{updated['tweet_url']}",
                        "disable_web_page_preview": True,
                    },
                )
        elif len(parts) == 2 and parts[0] == "verify":
            tweet_id = parts[1]
            bm = db.get_bookmark(tweet_id)
            if bm and msg_id:
                verified = asyncio.run(browser_inspector.verify_bookmark_offer(bm))
                if verified:
                    txt = (
                        f"🔍 Live Status: {verified['live_status'].upper()}\n"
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

    # 2. Text messages & commands
    msg = update.get("message") or update.get("edited_message")
    if not msg or not msg.get("text"):
        return

    chat_id = msg["chat"]["id"]
    text = msg["text"].strip()

    if text.startswith("/start"):
        _send(
            chat_id,
            f"👋 Hey Vijay! Your 24/7 Cloud Bookmark RAG bot is online.\n\n"
            f"Your Chat ID: `{chat_id}` (put this in Vercel & GitHub Secrets as `TELEGRAM_CHAT_ID`)\n\n"
            f"Commands:\n"
            f"• /todo — Pending verified freebies\n"
            f"• /deals — Latest deals found by Cloud Agent 1\n"
            f"• /intel — Latest AI/SWE/HW/IoT gems from Cloud Agent 2\n"
            f"• /graph <topic> — Knowledge Graph lookup\n"
            f"• /remind — AI prioritized digest\n"
            f"• /sync — Trigger instant cloud sync\n"
            f"• /stats — DB, Scouts & Knowledge Graph stats\n\n"
            f"Or ask any question to search your bookmarks + scout finds!",
            parse_mode="Markdown",
        )
        return

    if not _is_authorized(chat_id):
        return

    if text.startswith("/stats"):
        s = db.get_stats()
        _send(
            chat_id,
            f"📊 Bookmark RAG + Cloud Scouts Stats\n\n"
            f"• Total items: {s['total']}\n"
            f"  ├ Your bookmarks: {s['bookmarks_total']}\n"
            f"  ├ Agent 1 (Deals): {s['scout_deals']}\n"
            f"  └ Agent 2 (Tech Intel): {s['scout_intel']}\n"
            f"• Pending freebies: {s['pending']} (Live: {s['verified_active']} | Expired: {s['expired']})\n"
            f"• Completed: {s['completed']}\n"
            f"• Knowledge Graph: {s['kg_entities']} entities, {s['kg_edges']} edges",
        )
        return

    if text.startswith("/deals"):
        rows = db.list_by_source("agent_deals", limit=10)
        if not rows:
            _send(chat_id, "Agent 1 (Deals Hunter) hasn't saved any deals yet—first cloud run is on the way!")
            return
        lines = ["🎯 Agent 1 — Latest Worthwhile Deals & Freebies:\n"]
        for r in rows:
            lines.append(
                f"• [{r['worthwhile_score']}/10 | {r['live_status']}] {r['offer_title']}\n"
                f"  {r['offer_summary']}\n  {r['tweet_url']}"
            )
        _send(chat_id, "\n\n".join(lines))
        return

    if text.startswith("/intel"):
        rows = db.list_by_source("agent_intel", limit=10)
        if not rows:
            _send(chat_id, "Agent 2 (Tech/AI/HW/IoT Scout) hasn't saved any intel yet—first cloud run is on the way!")
            return
        lines = ["🧠 Agent 2 — Latest AI / ML / SWE / Hardware / IoT Intel:\n"]
        for r in rows:
            lines.append(
                f"• [{r['worthwhile_score']}/10 | {r['category']}] {r['offer_title']}\n"
                f"  {r['offer_summary']}\n  {r['tweet_url']}"
            )
        _send(chat_id, "\n\n".join(lines))
        return

    if text.startswith("/todo"):
        tasks = db.list_pending_freebies(limit=10)
        if not tasks:
            _send(chat_id, "🎉 No pending freebie tasks! All caught up.")
            return
        for t in tasks:
            steps = t.get("action_steps") or []
            steps_txt = "\n".join(f"• {s}" for s in steps) if steps else "• Open tweet to claim"
            prio = (t.get("priority") or "low").upper()
            live = (t.get("live_status") or "unverified").upper()
            page_note = f"\nPage check: {t['page_summary']}" if t.get("page_summary") else ""
            card = (
                f"🎁 [{prio} | {live}] {t.get('offer_title') or 'Freebie'}\n"
                f"{t.get('offer_summary') or ''}{page_note}\n\n"
                f"Steps:\n{steps_txt}\n\n"
                f"Deadline: {t.get('deadline') or 'None mentioned'}\n"
                f"{t['tweet_url']}"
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
            _send(chat_id, card, reply_markup=kb)
        return

    if text.startswith("/graph"):
        topic = text[len("/graph") :].strip()
        if not topic:
            _send(chat_id, "Usage: /graph <topic> (e.g. /graph student, /graph google, /graph gpu)")
            return
        rows = db.query_knowledge_graph(topic, limit=12)
        if not rows:
            _send(chat_id, f"No Knowledge Graph edges found for '{topic}'.")
            return
        lines = [f"🕸 Knowledge Graph for '{topic}':\n"]
        for r in rows:
            lines.append(
                f"• [{r['relation']} → {r['entity']}] {r.get('offer_title') or r['tweet_id']} "
                f"({r['priority']}/{r['live_status']}) {r['tweet_url']}"
            )
        _send(chat_id, "\n".join(lines))
        return

    if text.startswith("/remind"):
        pending = db.list_pending_freebies(limit=25)
        digest = ai_engine.build_reminder_digest(pending)
        _send(chat_id, digest)
        return

    if text.startswith("/sync"):
        _, status_msg = _trigger_github_sync()
        _send(chat_id, f"🔄 {status_msg}")
        return

    # Default: 4-Signal RRF + Knowledge Graph RAG Q&A
    q_vec = ai_engine.embed_text(text)
    matches = db.search_bookmarks(text, q_vec, limit=8)
    answer = ai_engine.rag_answer(text, matches)
    _send(chat_id, answer)


class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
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
        try:
            update = json.loads(raw.decode("utf-8"))
            handle_update(update)
        except Exception as exc:
            # Always return 200 to Telegram so it doesn't retry-storm on bad payloads
            print(f"[webhook] error: {exc}", file=sys.stderr)

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')
