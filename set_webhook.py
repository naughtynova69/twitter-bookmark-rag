from __future__ import annotations

import argparse
import os
import sys

import httpx

from config import settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Register your Vercel URL as the Telegram Bot webhook")
    parser.add_argument("vercel_url", help="Your deployed Vercel base URL, e.g. https://my-rag-bot.vercel.app")
    parser.add_argument("--secret", default=os.getenv("TELEGRAM_WEBHOOK_SECRET", ""), help="Optional webhook secret")
    args = parser.parse_args()

    if not settings.TELEGRAM_BOT_TOKEN:
        print("ERROR: Set TELEGRAM_BOT_TOKEN in .env first.", file=sys.stderr)
        sys.exit(1)

    webhook_url = args.vercel_url.rstrip("/") + "/api/telegram"
    payload = {"url": webhook_url, "drop_pending_updates": True}
    if args.secret:
        payload["secret_token"] = args.secret

    resp = httpx.post(
        f"https://api.telegram.org/bot{settings.TELEGRAM_BOT_TOKEN}/setWebhook",
        json=payload,
        timeout=15.0,
    )
    print(resp.status_code, resp.text)


if __name__ == "__main__":
    main()
