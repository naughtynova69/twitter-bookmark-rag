from __future__ import annotations

import asyncio
import logging

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

import ai_engine
import browser_inspector
import db
import sync_bookmarks
from config import settings

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("bookmark-bot")


def _is_authorized(update: Update) -> bool:
    if not settings.TELEGRAM_CHAT_ID:
        return True
    chat = update.effective_chat
    return bool(chat and str(chat.id) == settings.TELEGRAM_CHAT_ID)


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id if update.effective_chat else "unknown"
    msg = (
        f"👋 Hey Vijay! Your Twitter Bookmark RAG bot is online.\n\n"
        f"Your Chat ID: `{chat_id}` (put this in `.env` as `TELEGRAM_CHAT_ID`)\n\n"
        f"Commands:\n"
        f"• /todo — Pending verified freebies (with Done / Ignore / Re-check)\n"
        f"• /graph <topic> — Knowledge Graph lookup (e.g. /graph student, /graph google)\n"
        f"• /remind — AI digest of what to complete vs. skip\n"
        f"• /sync — Sync latest Twitter bookmarks right now\n"
        f"• /stats — Bookmarks, verified freebies & KG node counts\n\n"
        f"Or just ask any question — powered by 4-signal Hybrid RRF + Knowledge Graph RAG!"
    )
    await update.message.reply_text(msg, parse_mode="Markdown")


async def cmd_stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    s = db.get_stats()
    msg = (
        f"📊 Bookmark RAG + KG Stats\n\n"
        f"• Total bookmarks: {s['total']}\n"
        f"• Freebies detected: {s['freebies']}\n"
        f"• Pending (active/unverified): {s['pending']}\n"
        f"• Verified live: {s['verified_active']} | Expired: {s['expired']}\n"
        f"• Completed: {s['completed']}\n"
        f"• Knowledge Graph: {s['kg_entities']} entities, {s['kg_edges']} edges"
    )
    await update.message.reply_text(msg)


async def cmd_todo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    tasks = db.list_pending_freebies(limit=10)
    if not tasks:
        await update.message.reply_text("🎉 No pending freebie tasks! All caught up.")
        return

    for t in tasks:
        steps = t.get("action_steps") or []
        steps_txt = "\n".join(f"• {s}" for s in steps) if steps else "• Open tweet to claim"
        deadline = t.get("deadline") or "None mentioned"
        prio = (t.get("priority") or "low").upper()
        live = (t.get("live_status") or "unverified").upper()
        page_note = f"\nPage check: {t['page_summary']}" if t.get("page_summary") else ""
        text = (
            f"🎁 [{prio} | {live}] {t.get('offer_title') or 'Freebie'}\n"
            f"{t.get('offer_summary') or ''}{page_note}\n\n"
            f"Steps:\n{steps_txt}\n\n"
            f"Deadline: {deadline}\n"
            f"{t['tweet_url']}"
        )
        kb = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("✅ Done", callback_data=f"status:done:{t['tweet_id']}"),
                    InlineKeyboardButton("🚫 Ignore", callback_data=f"status:ignored:{t['tweet_id']}"),
                    InlineKeyboardButton("🔍 Re-check", callback_data=f"verify:{t['tweet_id']}"),
                ]
            ]
        )
        await update.message.reply_text(text, reply_markup=kb, disable_web_page_preview=True)


async def cmd_remind(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    await update.message.reply_text("🧠 Analyzing your pending freebies...")
    pending = db.list_pending_freebies(limit=25)
    digest = await asyncio.to_thread(ai_engine.build_reminder_digest, pending)
    await update.message.reply_text(digest[:4000], disable_web_page_preview=True)


async def cmd_sync(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    await update.message.reply_text("🔄 Syncing latest Twitter bookmarks...")
    try:
        res = await sync_bookmarks.sync_once(max_pages=1, notify=True)
        await update.message.reply_text(
            f"✅ Sync done: checked {res['fetched']}, added {res['inserted']} new, found {res['freebies']} freebie(s)."
        )
    except Exception as exc:
        await update.message.reply_text(f"❌ Sync failed: {exc}")


async def cmd_graph(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    topic = " ".join(context.args).strip() if context.args else ""
    if not topic:
        await update.message.reply_text("Usage: /graph <topic> (e.g. /graph student, /graph google, /graph gpu)")
        return
    rows = await asyncio.to_thread(db.query_knowledge_graph, topic, 12)
    if not rows:
        await update.message.reply_text(f"No Knowledge Graph edges found for '{topic}'.")
        return
    lines = [f"🕸 Knowledge Graph for '{topic}':\n"]
    for r in rows:
        lines.append(
            f"• [{r['relation']} → {r['entity']}] {r.get('offer_title') or r['tweet_id']} "
            f"({r['priority']}/{r['live_status']}) {r['tweet_url']}"
        )
    await update.message.reply_text("\n".join(lines)[:4000], disable_web_page_preview=True)


async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer()

    parts = query.data.split(":", 2)
    if len(parts) == 3 and parts[0] == "status":
        _, new_status, tweet_id = parts
        updated = db.set_task_status(tweet_id, new_status)
        if updated:
            label = "✅ Marked DONE" if new_status == "done" else "🚫 Ignored"
            title = updated.get("offer_title") or tweet_id
            await query.edit_message_text(f"{label}: {title}\n{updated['tweet_url']}")
    elif len(parts) == 2 and parts[0] == "verify":
        tweet_id = parts[1]
        bm = db.get_bookmark(tweet_id)
        if not bm:
            await query.edit_message_text("Bookmark not found.")
            return
        await query.edit_message_text(f"🔍 Checking live offer page for {bm.get('offer_title') or tweet_id}...")
        verified = await browser_inspector.verify_bookmark_offer(bm)
        if verified:
            await query.edit_message_text(
                f"🔍 Live Status: {verified['live_status'].upper()}\n"
                f"{verified.get('offer_title') or tweet_id}\n"
                f"Deadline: {verified.get('deadline') or 'None'}\n"
                f"{verified['tweet_url']}"
            )
        else:
            await query.edit_message_text(f"⚠️ Could not verify offer page for {bm['tweet_url']}")


async def on_question(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message or not update.message.text:
        return
    question = update.message.text.strip()
    if not question:
        return

    q_vec = await asyncio.to_thread(ai_engine.embed_text, question)
    matches = await asyncio.to_thread(db.search_bookmarks, question, q_vec, 8)
    answer = await asyncio.to_thread(ai_engine.rag_answer, question, matches)
    await update.message.reply_text(answer[:4000], disable_web_page_preview=True)


def main() -> None:
    if not settings.TELEGRAM_BOT_TOKEN:
        raise RuntimeError("Set TELEGRAM_BOT_TOKEN in .env first (get one from @BotFather).")

    app = Application.builder().token(settings.TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("stats", cmd_stats))
    app.add_handler(CommandHandler("todo", cmd_todo))
    app.add_handler(CommandHandler("graph", cmd_graph))
    app.add_handler(CommandHandler("remind", cmd_remind))
    app.add_handler(CommandHandler("sync", cmd_sync))
    app.add_handler(CallbackQueryHandler(on_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_question))

    logger.info("Starting Telegram bot polling...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
