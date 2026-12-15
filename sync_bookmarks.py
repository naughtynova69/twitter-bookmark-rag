from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

import ai_engine
import browser_inspector
import db
from config import settings


def _normalize_cookies_source() -> Path:
    """Load cookies from COOKIES_JSON env var (cloud/GitHub Actions) or local cookies.json."""
    env_json = os.getenv("COOKIES_JSON", "").strip()
    if env_json:
        raw = json.loads(env_json)
    else:
        if not settings.COOKIES_PATH.exists():
            raise FileNotFoundError(
                f"Cookies file not found at {settings.COOKIES_PATH} and COOKIES_JSON env var is empty."
            )
        raw = json.loads(settings.COOKIES_PATH.read_text(encoding="utf-8"))

    if isinstance(raw, dict):
        cookie_dict = raw
    elif isinstance(raw, list):
        cookie_dict = {
            item["name"]: item["value"]
            for item in raw
            if isinstance(item, dict) and "name" in item and "value" in item
        }
    else:
        raise ValueError("Unsupported cookies.json format")

    tmp = Path(tempfile.gettempdir()) / "tw_bookmark_rag_cookies.json"
    tmp.write_text(json.dumps(cookie_dict), encoding="utf-8")
    return tmp


def _extract_tweet_dict(tweet: Any) -> dict[str, Any]:
    tweet_id = str(getattr(tweet, "id", ""))
    user = getattr(tweet, "user", None)
    handle = getattr(user, "screen_name", None) or "unknown"
    name = getattr(user, "name", None) or handle
    text = getattr(tweet, "full_text", None) or getattr(tweet, "text", None) or ""
    created_at_raw = getattr(tweet, "created_at_datetime", None)
    if isinstance(created_at_raw, datetime):
        created_at = created_at_raw
    else:
        created_at = datetime.now(timezone.utc)

    urls: list[str] = []
    raw_urls = getattr(tweet, "urls", None) or []
    for u in raw_urls:
        if isinstance(u, dict):
            expanded = u.get("expanded_url") or u.get("url")
            if expanded:
                urls.append(expanded)
        elif isinstance(u, str):
            urls.append(u)

    return {
        "tweet_id": tweet_id,
        "author_handle": handle,
        "author_name": name,
        "text": text,
        "tweet_url": f"https://x.com/{handle}/status/{tweet_id}",
        "urls": urls,
        "created_at": created_at,
    }


async def _fetch_top_comments(client: Any, tweet_id: str, author_handle: str, limit: int = 4) -> list[dict[str, Any]]:
    """Fetch top replies (prioritizing author self-replies + highest-liked comments) for hidden codes/links."""
    try:
        full_tweet = await client.get_tweet_by_id(tweet_id)
        raw_replies = list(getattr(full_tweet, "replies", None) or [])
        if not raw_replies:
            return []
        parsed: list[dict[str, Any]] = []
        for r in raw_replies[:15]:
            r_user = getattr(r, "user", None)
            r_handle = getattr(r_user, "screen_name", None) or "user"
            r_text = getattr(r, "full_text", None) or getattr(r, "text", None) or ""
            r_likes = int(getattr(r, "favorite_count", 0) or 0)
            if not r_text.strip():
                continue
            parsed.append(
                {
                    "author": r_handle,
                    "is_author": r_handle.lower() == author_handle.lower(),
                    "likes": r_likes,
                    "text": r_text.strip()[:300],
                }
            )
        parsed.sort(key=lambda c: (not c["is_author"], -c["likes"]))
        return parsed[:limit]
    except Exception:
        return []


async def enrich_missing_comments(limit: int = 20) -> int:
    """Backfill top comments on existing bookmarks that don't have them yet."""
    from twikit import Client

    rows = db.list_bookmarks_needing_comments(limit=limit)
    if not rows:
        return 0
    cookie_file = _normalize_cookies_source()
    client = Client("en-US", timeout=25)
    client.load_cookies(str(cookie_file))
    updated = 0
    for r in rows:
        comments = await _fetch_top_comments(client, r["tweet_id"], r["author_handle"], limit=4)
        if comments:
            db.update_top_comments(r["tweet_id"], comments)
            updated += 1
        await asyncio.sleep(0.8)
    return updated


async def send_telegram_alert(bookmark: dict[str, Any]) -> bool:
    if not settings.TELEGRAM_BOT_TOKEN or not settings.TELEGRAM_CHAT_ID:
        return False

    steps = bookmark.get("action_steps") or []
    steps_md = "\n".join(f"• {s}" for s in steps) if steps else "• Open the tweet to claim"
    deadline = bookmark.get("deadline") or "None mentioned"
    prio = (bookmark.get("priority") or "low").upper()
    live = (bookmark.get("live_status") or "unverified").upper()
    tweet_snippet = (bookmark.get("text") or "").strip()[:450]
    page_note = f"\n🔍 Page check: {bookmark['page_summary']}" if bookmark.get("page_summary") else ""
    comments = bookmark.get("top_comments") or []
    comment_note = (
        f"\n💬 Top reply (@{comments[0]['author']}): {comments[0]['text'][:180]}"
        if comments
        else ""
    )
    ext_links = [u for u in (bookmark.get("urls") or []) if "x.com" not in u and "twitter.com" not in u][:2]
    links_note = ("\n🔗 Links: " + " | ".join(ext_links)) if ext_links else ""

    msg = (
        f"🎁 New Freebie [{prio} | {live}]\n\n"
        f"{bookmark.get('offer_title') or 'Untitled Offer'}\n"
        f"📝 Tweet (@{bookmark.get('author_handle','?')}):\n{tweet_snippet}"
        f"{comment_note}{page_note}{links_note}\n\n"
        f"Steps to complete:\n{steps_md}\n\n"
        f"⏰ Deadline: {deadline}\n"
        f"🐦 {bookmark['tweet_url']}"
    )

    reply_markup = {
        "inline_keyboard": [
            [
                {"text": "✅ Done", "callback_data": f"status:done:{bookmark['tweet_id']}"},
                {"text": "🚫 Ignore", "callback_data": f"status:ignored:{bookmark['tweet_id']}"},
                {"text": "🔍 Re-check", "callback_data": f"verify:{bookmark['tweet_id']}"},
            ]
        ]
    }

    url = f"https://api.telegram.org/bot{settings.TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": settings.TELEGRAM_CHAT_ID,
        "text": msg,
        "disable_web_page_preview": False,
        "reply_markup": reply_markup,
    }
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(url, json=payload)
                return resp.status_code == 200
        except Exception as exc:
            if attempt == 0:
                await asyncio.sleep(2.0)
                continue
            print(f"[telegram] alert send failed: {repr(exc)}", file=sys.stderr)
            return False
    return False


async def send_telegram_text(text: str, parse_mode: str | None = "HTML") -> bool:
    if not settings.TELEGRAM_BOT_TOKEN or not settings.TELEGRAM_CHAT_ID:
        return False
    url = f"https://api.telegram.org/bot{settings.TELEGRAM_BOT_TOKEN}/sendMessage"
    payload: dict[str, Any] = {
        "chat_id": settings.TELEGRAM_CHAT_ID,
        "text": text[:4000],
        "disable_web_page_preview": True,
    }
    if parse_mode:
        payload["parse_mode"] = parse_mode
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(url, json=payload)
                if resp.status_code != 200 and parse_mode:
                    # Auto-fallback to plain text so a reminder is NEVER dropped
                    payload.pop("parse_mode", None)
                    resp = await client.post(url, json=payload)
                if resp.status_code != 200:
                    print(f"[telegram] send failed {resp.status_code}: {resp.text[:200]}", file=sys.stderr)
                return resp.status_code == 200
        except Exception as exc:
            if attempt == 0:
                await asyncio.sleep(2.0)
                continue
            print(f"[telegram] text send failed: {repr(exc)}", file=sys.stderr)
            return False
    return False


async def sync_once(
    max_pages: int = 1,
    page_size: int = 20,
    notify: bool = True,
    stop_on_existing: bool = True,
) -> dict[str, int]:
    from twikit import Client

    cookie_file = _normalize_cookies_source()
    client = Client("en-US", timeout=25)
    client.load_cookies(str(cookie_file))

    fetched = 0
    inserted = 0
    freebies_found = 0

    page = None
    for attempt in range(2):
        try:
            page = await client.get_bookmarks(count=page_size)
            break
        except Exception as exc:
            if attempt == 0 and any(k in repr(exc).lower() for k in ("timeout", "connect", "protocol", "502", "503")):
                await asyncio.sleep(3.0)
                continue
            raise
    page_num = 0
    seen_page_ids: set[str] = set()

    while page and page_num < max_pages:
        page_num += 1
        tweets = [_extract_tweet_dict(t) for t in page if getattr(t, "id", None)]
        if not tweets:
            break

        # Guard against X cursor looping on the last page
        page_sig = tweets[0]["tweet_id"]
        if page_sig in seen_page_ids:
            break
        seen_page_ids.add(page_sig)

        fetched += len(tweets)
        existing = db.get_existing_tweet_ids([t["tweet_id"] for t in tweets])
        new_tweets = [t for t in tweets if t["tweet_id"] not in existing]

        if new_tweets:
            # Fetch top replies for new bookmarks (capped at 10/page during backfill for X rate-limit safety)
            comment_cap = 10 if stop_on_existing else 5
            for t in new_tweets[:comment_cap]:
                t["top_comments"] = await _fetch_top_comments(client, t["tweet_id"], t["author_handle"], limit=4)
                await asyncio.sleep(0.5)

            analyses = ai_engine.analyze_bookmarks_batch(new_tweets)
            records: list[dict[str, Any]] = []
            for t in new_tweets:
                analysis = analyses[t["tweet_id"]]
                embed_input = f"{analysis['offer_title']}\n{analysis['offer_summary']}\n{t['text']}"
                embedding = ai_engine.embed_text(embed_input)

                record = {**t, **analysis, "source": "bookmark", "worthwhile_score": 8, "embedding": embedding, "notified": False}
                db.upsert_bookmark(record)
                inserted += 1
                records.append(record)

            # Verify freebie offer pages concurrently (4x faster than serial)
            freebie_records = [r for r in records if r["is_freebie"]]
            if freebie_records and settings.VERIFY_OFFER_PAGES:
                sem = asyncio.Semaphore(4)

                async def _verify_one(rec: dict[str, Any]) -> None:
                    async with sem:
                        verified = await browser_inspector.verify_bookmark_offer(rec)
                        if verified:
                            rec["live_status"] = verified["live_status"]
                            rec["status"] = verified["status"]
                            if verified.get("deadline"):
                                rec["deadline"] = verified["deadline"]

                await asyncio.gather(*(_verify_one(r) for r in freebie_records))

            for record in freebie_records:
                if record.get("live_status") != "expired":
                    freebies_found += 1
                    if notify and await send_telegram_alert(record):
                        db.mark_notified([record["tweet_id"]])

        # On incremental sync, stop early once we hit already-synced bookmarks
        if stop_on_existing and (max_pages == 1 or len(new_tweets) < len(tweets)):
            break

        # Polite pacing during deep backfill so X doesn't rate-limit the cursor
        if page_num < max_pages:
            await asyncio.sleep(1.2)
        try:
            page = await page.next()
        except Exception:
            break

    # Refresh Graphify topology & personalized scores after inserting new bookmarks
    if inserted > 0:
        try:
            import graph_analyzer
            import profile_engine

            graph_analyzer.build_graph_analysis(export_local=False)
            profile_engine.rebuild_user_profile([])
        except Exception:
            pass

    return {"fetched": fetched, "inserted": inserted, "freebies": freebies_found, "pages": page_num}


async def send_digest() -> str:
    import graph_analyzer

    pending = db.list_pending_freebies(limit=10)
    g_sum = graph_analyzer.get_cached_summary()
    p_sum = db.get_user_profile_summary()
    digest = ai_engine.build_reminder_digest(pending, graph_summary=g_sum, profile_summary=p_sum)
    await send_telegram_text("📋 <b>Your Top 10 Priority Freebie Reminders</b>\n\n" + digest, parse_mode="HTML")
    return digest


async def send_nudge() -> bool:
    """Send 1 crisp, rotating high-priority freebie reminder card every 30 minutes."""
    item = db.pop_next_nudge_freebie()
    if not item:
        return False
    return await send_telegram_alert(item)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync X/Twitter bookmarks into Neon RAG DB")
    parser.add_argument("--backfill", type=int, default=1, help="Number of bookmark pages to fetch (default: 1)")
    parser.add_argument("--full-backfill", action="store_true", help="Walk ALL historical bookmark pages from day 1")
    parser.add_argument("--enrich-comments", type=int, default=0, help="Backfill top comments on N existing bookmarks")
    parser.add_argument("--no-notify", action="store_true", help="Skip sending Telegram alerts during sync")
    parser.add_argument("--digest", action="store_true", help="Send a reminder digest of pending freebies")
    parser.add_argument("--nudge", action="store_true", help="Send 1 rotating high-priority 30-min reminder card")
    args = parser.parse_args()

    if args.nudge:
        ok = asyncio.run(send_nudge())
        print(f"[nudge] sent={ok}")
        return

    if args.enrich_comments > 0:
        n = asyncio.run(enrich_missing_comments(limit=args.enrich_comments))
        print(f"[comments] enriched={n}")
        return

    if args.digest:
        digest = asyncio.run(send_digest())
        print(digest)
        return

    try:
        if args.full_backfill:
            result = asyncio.run(
                sync_once(max_pages=200, notify=False, stop_on_existing=False)
            )
        else:
            result = asyncio.run(
                sync_once(max_pages=max(1, args.backfill), notify=not args.no_notify, stop_on_existing=True)
            )
        print(
            f"[sync] pages={result['pages']} fetched={result['fetched']} new={result['inserted']} freebies={result['freebies']}"
        )
    except Exception as exc:
        print(f"[sync] ERROR: {repr(exc)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
