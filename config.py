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
    LLM_FAST_MODEL: str = os.getenv("LLM_FAST_MODEL", "qwen/qwen3.8-27b").strip()
    CLOUDFLARE_ACCOUNT_ID: str = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    CLOUDFLARE_API_TOKEN: str = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    CLOUDFLARE_MODEL: str = os.getenv("CLOUDFLARE_MODEL", "@cf/meta/llama-3.1-8b-instruct-fast").strip()
    CLOUDFLARE_EMBED_MODEL: str = os.getenv("CLOUDFLARE_EMBED_MODEL", "@cf/baai/bge-small-en-v1.5").strip()

    # Requesty Chief Orchestrator & Long-Context / Vision Specialists (200 free req/day org cap)
    REQUESTY_BASE_URL: str = os.getenv("REQUESTY_BASE_URL", "https://router.requesty.ai/v1").strip()
    REQUESTY_API_KEY: str = os.getenv("REQUESTY_API_KEY", "").strip()
    REQUESTY_ORCHESTRATOR_MODEL: str = os.getenv(
        "REQUESTY_ORCHESTRATOR_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"
    ).strip()
    REQUESTY_LIGHTNING_MODEL: str = os.getenv(
        "REQUESTY_LIGHTNING_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"
    ).strip()
    REQUESTY_VISION_MODEL: str = os.getenv("REQUESTY_VISION_MODEL", "google/gemma-4-31b-it").strip()
    REQUESTY_DAILY_CAP: int = int(os.getenv("REQUESTY_DAILY_CAP", "180"))
    REQUESTY_CRON_CAP: int = int(os.getenv("REQUESTY_CRON_CAP", "145"))

    # NVIDIA NIM ($0 developer prototyping pool, ~40 RPM, no fixed RPD cap)
    NVIDIA_NIM_BASE_URL: str = os.getenv("NVIDIA_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1").strip()
    NVIDIA_NIM_API_KEY: str = os.getenv("NVIDIA_NIM_API_KEY", "").strip()
    NVIDIA_NIM_MODEL: str = os.getenv("NVIDIA_NIM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b").strip()
    NVIDIA_NIM_FAST_MODEL: str = os.getenv("NVIDIA_NIM_FAST_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b").strip()

    # Google AI Studio ($0 no-billing: frontier Gemini 2.5/3.5/3.8 Flash + native multimodal)
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip()
    GEMINI_CHIEF_MODEL: str = os.getenv("GEMINI_CHIEF_MODEL", "gemini-2.5-flash").strip()
    BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "10"))

    TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    COOKIES_PATH: Path = (BASE_DIR / os.getenv("COOKIES_PATH", "cookies.json")).resolve()
    BROWSER_PROFILE_DIR: Path = (BASE_DIR / os.getenv("BROWSER_PROFILE_DIR", "browser_profile")).resolve()
    USE_EMBEDDINGS: bool = os.getenv("USE_EMBEDDINGS", "true").lower() in ("1", "true", "yes")
    VERIFY_OFFER_PAGES: bool = os.getenv("VERIFY_OFFER_PAGES", "true").lower() in ("1", "true", "yes")


settings = Settings()
