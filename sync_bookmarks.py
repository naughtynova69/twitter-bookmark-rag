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


async def send_telegram_alert(bookmark: dict[str, Any]) -> bool:
    if not settings.TELEGRAM_BOT_TOKEN or not settings.TELEGRAM_CHAT_ID:
        return False

    steps = bookmark.get("action_steps") or []
    steps_md = "\n".join(f"• {s}" for s in steps) if steps else "• Open the tweet to claim"
    deadline = bookmark.get("deadline") or "None mentioned"
    prio = (bookmark.get("priority") or "low").upper()
    live = (bookmark.get("live_status") or "unverified").upper()
    page_note = f"\nPage check: {bookmark['page_summary']}" if bookmark.get("page_summary") else ""

    msg = (
        f"🎁 New Freebie Bookmark [{prio} | {live}]\n\n"
        f"{bookmark.get('offer_title') or 'Untitled Offer'}\n"
        f"{bookmark.get('offer_summary') or ''}{page_note}\n\n"
        f"Steps to complete:\n{steps_md}\n\n"
        f"Deadline: {deadline}\n"
        f"Link: {bookmark['tweet_url']}"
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
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
            url,
            json={
                "chat_id": settings.TELEGRAM_CHAT_ID,
                "text": msg,
                "disable_web_page_preview": False,
                "reply_markup": reply_markup,
            },
        )
        return resp.status_code == 200


async def send_telegram_text(text: str) -> bool:
    if not settings.TELEGRAM_BOT_TOKEN or not settings.TELEGRAM_CHAT_ID:
        return False
    url = f"https://api.telegram.org/bot{settings.TELEGRAM_BOT_TOKEN}/sendMessage"
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
            url,
            json={
                "chat_id": settings.TELEGRAM_CHAT_ID,
                "text": text[:4000],
                "disable_web_page_preview": True,
            },
        )
        return resp.status_code == 200


async def sync_once(
    max_pages: int = 1,
    page_size: int = 20,
    notify: bool = True,
    stop_on_existing: bool = True,
) -> dict[str, int]:
    from twikit import Client

    cookie_file = _normalize_cookies_source()
    client = Client("en-US")
    client.load_cookies(str(cookie_file))

    fetched = 0
    inserted = 0
    freebies_found = 0

    page = await client.get_bookmarks(count=page_size)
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

    return {"fetched": fetched, "inserted": inserted, "freebies": freebies_found, "pages": page_num}


async def send_digest() -> str:
    pending = db.list_pending_freebies(limit=25)
    digest = ai_engine.build_reminder_digest(pending)
    await send_telegram_text("📋 Your Freebie Reminder Digest\n\n" + digest)
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync X/Twitter bookmarks into Neon RAG DB")
    parser.add_argument("--backfill", type=int, default=1, help="Number of bookmark pages to fetch (default: 1)")
    parser.add_argument("--full-backfill", action="store_true", help="Walk ALL historical bookmark pages from day 1")
    parser.add_argument("--no-notify", action="store_true", help="Skip sending Telegram alerts during sync")
    parser.add_argument("--digest", action="store_true", help="Send a reminder digest of pending freebies")
    args = parser.parse_args()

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
        print(f"[sync] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
