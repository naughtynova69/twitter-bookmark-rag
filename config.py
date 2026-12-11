from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    DATABASE_URL: str = os.getenv("DATABASE_URL", "").strip()
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").strip()
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "").strip()
    LLM_MODEL: str = os.getenv("LLM_MODEL", "openai/gpt-oss-120b").strip()
    LLM_FAST_MODEL: str = os.getenv("LLM_FAST_MODEL", "openai/gpt-oss-20b").strip()
    CLOUDFLARE_ACCOUNT_ID: str = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    CLOUDFLARE_API_TOKEN: str = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    CLOUDFLARE_MODEL: str = os.getenv("CLOUDFLARE_MODEL", "@cf/meta/llama-3.1-8b-instruct-fast").strip()
    BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "10"))

    TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    COOKIES_PATH: Path = (BASE_DIR / os.getenv("COOKIES_PATH", "cookies.json")).resolve()
    BROWSER_PROFILE_DIR: Path = (BASE_DIR / os.getenv("BROWSER_PROFILE_DIR", "browser_profile")).resolve()
    USE_EMBEDDINGS: bool = os.getenv("USE_EMBEDDINGS", "false").lower() in ("1", "true", "yes")
    VERIFY_OFFER_PAGES: bool = os.getenv("VERIFY_OFFER_PAGES", "true").lower() in ("1", "true", "yes")


settings = Settings()
