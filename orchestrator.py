from __future__ import annotations

import json
import logging
from typing import Any

from openai import OpenAI

import ai_engine
from config import settings

logger = logging.getLogger("orchestrator")

_cf_client: OpenAI | None = None


def _get_cloudflare_client() -> OpenAI | None:
    global _cf_client
    if not settings.CLOUDFLARE_ACCOUNT_ID or not settings.CLOUDFLARE_API_TOKEN:
        return None
    if _cf_client is None:
        _cf_client = OpenAI(
            base_url=f"https://api.cloudflare.com/client/v4/accounts/{settings.CLOUDFLARE_ACCOUNT_ID}/ai/v1",
            api_key=settings.CLOUDFLARE_API_TOKEN,
            timeout=30.0,
            max_retries=1,
        )
    return _cf_client


def orchestrator_chat(
    system_prompt: str,
    user_prompt: str,
    *,
    json_mode: bool = True,
    max_tokens: int = 450,
) -> tuple[str, str]:
    """
    Ultra-low-token Code-Mode Orchestrator:
    1) Primary: Cloudflare Workers AI (10,000 free Neurons/day, OpenAI-compatible) if configured.
    2) Fallback: Groq fast tier (`openai/gpt-oss-20b`) with zero downtime.
    Returns (response_text, provider_used).
    """
    cf = _get_cloudflare_client()
    if cf is not None:
        try:
            kwargs: dict[str, Any] = {
                "model": settings.CLOUDFLARE_MODEL,
                "temperature": 0.15,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = cf.chat.completions.create(**kwargs)
            content = (resp.choices[0].message.content or "").strip()
            if content:
                return content, f"cloudflare:{settings.CLOUDFLARE_MODEL}"
        except Exception as exc:
            logger.warning("Cloudflare Workers AI fallback to Groq: %s", exc)

    text = ai_engine._chat(
        system_prompt,
        user_prompt,
        tier="fast",
        temperature=0.15,
        json_mode=json_mode,
        max_tokens=max_tokens,
    )
    return text, f"groq:{settings.LLM_FAST_MODEL}"


def orchestrator_status() -> str:
    if settings.CLOUDFLARE_ACCOUNT_ID and settings.CLOUDFLARE_API_TOKEN:
        return f"Cloudflare Workers AI ({settings.CLOUDFLARE_MODEL}) + Groq Fallback"
    return f"Groq ({settings.LLM_FAST_MODEL}) — add CLOUDFLARE_ACCOUNT_ID/TOKEN to enable CF Primary"
