from __future__ import annotations

import json
import logging
import time
from typing import Any

import httpx
from openai import OpenAI

import ai_engine
import db
import jarvis_fast
from config import settings

logger = logging.getLogger("orchestrator")

_cf_client: OpenAI | None = None
_req_client: OpenAI | None = None
_nim_client: OpenAI | None = None
_http_pool: httpx.Client | None = None


def _get_http_pool() -> httpx.Client:
    """Persistent HTTP/2 connection pool to eliminate repeated TLS handshakes (~100-200ms saved/call)."""
    global _http_pool
    if _http_pool is None:
        _http_pool = httpx.Client(
            timeout=35.0,
            limits=httpx.Limits(max_keepalive_connections=12, max_connections=24),
        )
    return _http_pool


def _get_cloudflare_client() -> OpenAI | None:
    global _cf_client
    if not settings.CLOUDFLARE_ACCOUNT_ID or not settings.CLOUDFLARE_API_TOKEN:
        return None
    if _cf_client is None:
        _cf_client = OpenAI(
            base_url=f"https://api.cloudflare.com/client/v4/accounts/{settings.CLOUDFLARE_ACCOUNT_ID}/ai/v1",
            api_key=settings.CLOUDFLARE_API_TOKEN,
            timeout=25.0,
            max_retries=1,
            http_client=_get_http_pool(),
        )
    return _cf_client


def _get_requesty_client() -> OpenAI | None:
    global _req_client
    if not settings.REQUESTY_API_KEY:
        return None
    if _req_client is None:
        _req_client = OpenAI(
            base_url=settings.REQUESTY_BASE_URL,
            api_key=settings.REQUESTY_API_KEY,
            timeout=45.0,
            max_retries=1,
            http_client=_get_http_pool(),
        )
    return _req_client


def _get_nim_client() -> OpenAI | None:
    global _nim_client
    if not settings.NVIDIA_NIM_API_KEY:
        return None
    if _nim_client is None:
        _nim_client = OpenAI(
            base_url=settings.NVIDIA_NIM_BASE_URL,
            api_key=settings.NVIDIA_NIM_API_KEY,
            timeout=45.0,
            max_retries=1,
            http_client=_get_http_pool(),
        )
    return _nim_client


# ---------------------------------------------------------------------------
# TIER 0/1: Ultra-Fast Cloudflare Embeddings (384-dim pgvector, ~60ms, $0)
# ---------------------------------------------------------------------------
def embed_text_cloudflare(text: str, timeout_s: float = 1.8) -> list[float] | None:
    """Generate 384-dim bge-small-en-v1.5 embeddings via Cloudflare Workers AI (works on Vercel, 0 Requesty calls)."""
    if not settings.CLOUDFLARE_ACCOUNT_ID or not settings.CLOUDFLARE_API_TOKEN:
        return None
    cleaned = jarvis_fast.compress_text(text, max_chars=480)
    if not cleaned:
        return None
    t0 = time.perf_counter()
    try:
        r = _get_http_pool().post(
            f"https://api.cloudflare.com/client/v4/accounts/{settings.CLOUDFLARE_ACCOUNT_ID}/ai/run/{settings.CLOUDFLARE_EMBED_MODEL}",
            headers={"Authorization": f"Bearer {settings.CLOUDFLARE_API_TOKEN}"},
            json={"text": [cleaned]},
            timeout=timeout_s,
        )
        r.raise_for_status()
        data = (r.json().get("result") or {}).get("data") or []
        if data and isinstance(data[0], list) and len(data[0]) == 384:
            ms = int((time.perf_counter() - t0) * 1000)
            jarvis_fast.record_api_call("cloudflare", settings.CLOUDFLARE_EMBED_MODEL, latency_ms=ms)
            return [float(x) for x in data[0]]
    except Exception as exc:
        logger.debug("Cloudflare embed skipped: %s", exc)
    return None


# ---------------------------------------------------------------------------
# TIER 1: Ultra-Low-Latency Worker Orchestrator (Cloudflare 8B -> Groq 20B)
# ---------------------------------------------------------------------------
def orchestrator_chat(
    system_prompt: str,
    user_prompt: str,
    *,
    json_mode: bool = True,
    max_tokens: int = 450,
) -> tuple[str, str]:
    """
    Tier-1 Fast Worker (0 Requesty calls!):
    1) Primary: Cloudflare Workers AI (@cf/meta/llama-3.1-8b-instruct-fast, ~200ms).
    2) Fallback: Groq fast tier (openai/gpt-oss-20b).
    """
    t0 = time.perf_counter()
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
            resp = cf.chat.completions.create(**kwargs, timeout=3.5)
            content = (resp.choices[0].message.content or "").strip()
            if content:
                ms = int((time.perf_counter() - t0) * 1000)
                jarvis_fast.record_api_call("cloudflare", settings.CLOUDFLARE_MODEL, latency_ms=ms)
                return content, f"cloudflare:{settings.CLOUDFLARE_MODEL}"
        except Exception as exc:
            logger.warning("Cloudflare Workers AI fallback to Groq: %s", exc)

    t1 = time.perf_counter()
    text = ai_engine._chat(
        system_prompt,
        user_prompt,
        tier="fast",
        temperature=0.15,
        json_mode=json_mode,
        max_tokens=max_tokens,
    )
    jarvis_fast.record_api_call("groq", settings.LLM_FAST_MODEL, latency_ms=int((time.perf_counter() - t1) * 1000))
    return text, f"groq:{settings.LLM_FAST_MODEL}"


# ---------------------------------------------------------------------------
# TIER 2/3 (Google AI Studio — $0, 1M ctx, 2.0s Gemini 3.5 / 5.5s Gemini 3.8)
# ---------------------------------------------------------------------------
def gemini_chat(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str | None = None,
    json_mode: bool = False,
    max_tokens: int = 1100,
    temperature: float = 0.25,
    thinking_budget: int = 0,
    saved_chars: int = 0,
    timeout_s: float = 5.5,
) -> tuple[str, str] | None:
    """Fast $0 Google AI Studio chat with strict timeout so 503/hangs immediately fall back to Groq (<6s total!)."""
    if not settings.GEMINI_API_KEY:
        return None
    m = model or settings.GEMINI_MODEL
    t0 = time.perf_counter()
    gen_cfg: dict[str, Any] = {
        "temperature": max(temperature, 0.05),
        "maxOutputTokens": max_tokens,
    }
    if "lite" not in m.lower():
        gen_cfg["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"
    body: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": gen_cfg,
    }
    try:
        r = _get_http_pool().post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",
            headers={"x-goog-api-key": settings.GEMINI_API_KEY},
            json=body,
            timeout=timeout_s,
        )
        r.raise_for_status()
        cands = r.json().get("candidates") or []
        parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
        text = "".join(str(p.get("text") or "") for p in parts if not p.get("thought")).strip()
        if text:
            ms = int((time.perf_counter() - t0) * 1000)
            jarvis_fast.record_api_call("gemini", m, latency_ms=ms, saved_chars=saved_chars)
            return text, f"gemini:{m}"
    except Exception as exc:
        logger.warning("Gemini (%s) fallback: %s", m, exc)
    return None


# ---------------------------------------------------------------------------
# TIER 2a: NVIDIA NIM ($0 prototyping, ~40 RPM, no fixed daily RPD cap!)
#   - Fast live chat / batch fallback: nvidia/nemotron-3.5-lightning-30b-a3b (~0.4s)
#   - Deep synthesis: qwen/qwen4-35b-a3b (~0.5s w/ thinking off)
# ---------------------------------------------------------------------------
def nim_chat(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str | None = None,
    json_mode: bool = False,
    max_tokens: int = 1100,
    temperature: float = 0.25,
    enable_thinking: bool = False,
    saved_chars: int = 0,
    timeout_s: float = 5.0,
) -> tuple[str, str] | None:
    """Fast $0 NVIDIA NIM chat with strict timeout and thinking control."""
    nim = _get_nim_client()
    if nim is None:
        return None
    m = model or settings.NVIDIA_NIM_FAST_MODEL
    t0 = time.perf_counter()
    try:
        kwargs: dict[str, Any] = {
            "model": m,
            "temperature": max(temperature, 0.05),
            "max_tokens": max(max_tokens, 750) if enable_thinking else max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "extra_body": {"chat_template_kwargs": {"enable_thinking": enable_thinking}},
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = nim.chat.completions.create(**kwargs, timeout=timeout_s)
        content = (resp.choices[0].message.content or "").strip()
        if content:
            ms = int((time.perf_counter() - t0) * 1000)
            jarvis_fast.record_api_call("nvidia_nim", m, latency_ms=ms, saved_chars=saved_chars)
            return content, f"nvidia_nim:{m}"
    except Exception as exc:
        logger.warning("NVIDIA NIM (%s) fallback: %s", m, exc)
    return None


# ---------------------------------------------------------------------------
# TIER 2b & TIER 3: Chief Orchestrator (Gemini 3.8 Flash / Nemotron-3-Ultra)
# ---------------------------------------------------------------------------
def chief_orchestrate(
    system_prompt: str,
    user_prompt: str,
    *,
    role: str = "ultra",
    interactive: bool = False,
    json_mode: bool = False,
    max_tokens: int = 1200,
    temperature: float = 0.25,
    saved_chars: int = 0,
) -> tuple[str, str]:
    """
    Budget-guarded Chief Orchestrator:
    - interactive=True  (live Telegram /deep on Vercel):
        1) NVIDIA NIM qwen/qwen4-35b-a3b (~0.5s, 40 RPM)
        2) Google AI Studio gemini-2.5-flash
        3) Requesty nemotron-3.5-lightning-30b (daily 180/200 cap)
        4) Groq gpt-oss-120b / Cloudflare 8B
    - interactive=False (background GitHub Actions crons — zero 404/503 stall):
        1) NVIDIA NIM qwen/qwen4-35b-a3b (no daily RPD cap!)
        2) Requesty nemotron-3.5-lightning-30b (resetting 200/day pool)
        3) Google AI Studio gemini-2.5-flash
        4) Groq gpt-oss-120b / Cloudflare 8B
    """
    req = _get_requesty_client()
    nim = _get_nim_client()
    allowed, used = jarvis_fast.can_use_requesty(
        interactive=interactive,
        hard_cap=settings.REQUESTY_DAILY_CAP,
        cron_cap=settings.REQUESTY_CRON_CAP,
    )
    req_model = settings.REQUESTY_LIGHTNING_MODEL if role == "lightning" else settings.REQUESTY_ORCHESTRATOR_MODEL
    nim_model = settings.NVIDIA_NIM_FAST_MODEL if role == "lightning" else settings.NVIDIA_NIM_MODEL
    gem_model = settings.GEMINI_MODEL if role == "lightning" else settings.GEMINI_CHIEF_MODEL
    safe_max = max(max_tokens, 750)

    def _try_gemini() -> tuple[str, str] | None:
        return gemini_chat(
            system_prompt,
            user_prompt,
            model=gem_model,
            json_mode=json_mode,
            max_tokens=max_tokens,
            temperature=temperature,
            thinking_budget=0,
            saved_chars=saved_chars,
            timeout_s=8.5 if interactive else 12.0,
        )

    def _try_nim() -> tuple[str, str] | None:
        return nim_chat(
            system_prompt,
            user_prompt,
            model=nim_model,
            json_mode=json_mode,
            max_tokens=safe_max,
            temperature=temperature,
            enable_thinking=not interactive,
            saved_chars=saved_chars,
            timeout_s=7.5 if interactive else 25.0,
        )

    def _try_requesty() -> tuple[str, str] | None:
        if req is None or not allowed:
            return None
        t0 = time.perf_counter()
        try:
            kwargs: dict[str, Any] = {
                "model": req_model,
                "temperature": max(temperature, 0.05),
                "max_tokens": safe_max,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = req.chat.completions.create(**kwargs)
            content = (resp.choices[0].message.content or "").strip()
            if content:
                ms = int((time.perf_counter() - t0) * 1000)
                jarvis_fast.record_api_call("requesty", req_model, latency_ms=ms, saved_chars=saved_chars)
                return content, f"requesty:{req_model} ({used + 1}/{settings.REQUESTY_DAILY_CAP} today)"
        except Exception as exc:
            logger.warning("Requesty (%s) fallback: %s", req_model, exc)
        return None

    order = (_try_nim, _try_gemini, _try_requesty) if interactive else (_try_nim, _try_requesty, _try_gemini)
    for fn in order:
        hit = fn()
        if hit is not None:
            return hit

    # Extra high-quota fallback: Gemini 3.5 Flash (faster & separate quota from 3.8 Flash!)
    if gem_model != settings.GEMINI_MODEL:
        g35 = gemini_chat(
            system_prompt,
            user_prompt,
            model=settings.GEMINI_MODEL,
            json_mode=json_mode,
            max_tokens=max_tokens,
            temperature=temperature,
            thinking_budget=0,
            saved_chars=saved_chars,
            timeout_s=10.0,
        )
        if g35 is not None:
            return g35

    t1 = time.perf_counter()
    try:
        text = ai_engine._chat(
            system_prompt,
            user_prompt,
            tier="smart",
            temperature=temperature,
            json_mode=json_mode,
            max_tokens=max_tokens,
        )
        jarvis_fast.record_api_call(
            "groq",
            settings.LLM_MODEL,
            latency_ms=int((time.perf_counter() - t1) * 1000),
            saved_chars=saved_chars,
        )
        return text, f"groq:{settings.LLM_MODEL}"
    except Exception as exc:
        logger.warning("Groq exhausted in chief_orchestrate, falling back to Cloudflare 8B: %s", exc)
        return orchestrator_chat(
            system_prompt,
            user_prompt,
            json_mode=json_mode,
            max_tokens=min(max_tokens, 900),
        )


# ---------------------------------------------------------------------------
# Chief Orchestrator Directive Loop (1 packed call every 4h = max 6 calls/day!)
# Instructs Cloudflare & Groq worker models where to hunt & how to sort RAG.
# ---------------------------------------------------------------------------
DIRECTIVE_SYSTEM = (
    "You are Nemotron-3-Ultra, Chief Orchestrator of Vijay's 24/7 Jarvis Intelligence Fleet.\n"
    "You NEVER do repetitive batch work; instead you issue compact strategic directives to cheaper "
    "Cloudflare 8B and Groq 20B/120B worker agents.\n"
    "Given compressed DB telemetry, agent yields, and Vijay's SWE/AI/Hardware/Grants profile, return ONLY JSON:\n"
    "{\n"
    '  "priority_domains": ["agent_ai", "agent_grants"],\n'
    '  "worker_queries": {"agent_ai": "query", "agent_cloud": "query", "agent_grants": "query"},\n'
    '  "rag_sort_weights": {"quality": 0.65, "recency": 0.25, "working_bonus": 0.10},\n'
    '  "drop_noise_hints": ["phrase1", "phrase2"],\n'
    '  "executive_note": "1 crisp sentence for Vijay"\n'
    "}"
)


def generate_fleet_directive(force: bool = False) -> dict[str, Any]:
    """
    Nemotron-3-Ultra Strategic Directive (cached 4h in Neon -> <=6 Requesty calls/day!).
    Tells Cloudflare & Groq workers what queries to prioritize and how to weight RAG sorting.
    """
    if not force:
        cached = jarvis_fast.get_cached_directive()
        if cached:
            return cached

    stats = db.get_stats()
    agents = db.get_agent_dashboard()
    profile = db.get_user_profile_summary() or "SWE, AI/ML, VPS/Cloud, Hardware/IoT, Hackathons/Grants ($0 freebies)"
    agent_lines = [
        f"{a['agent_id']}:kept={a['last_kept']}/{a['last_scanned']},total={a['total_items']},st={a['status']}"
        for a in agents
    ]
    packed_prompt = (
        f"DB: total={stats['total']}, bm={stats['bookmarks_total']}, live={stats['verified_active']}, "
        f"pending={stats['pending']}, kg={stats['kg_entities']}e/{stats['kg_edges']}r\n"
        f"Agents: {' | '.join(agent_lines) or 'initializing'}\n"
        f"Profile: {jarvis_fast.compress_text(profile, 280)}\n"
        "HARD RULES: Accept $0 / debit verification / $1 refundable hold / Firebase Spark (no billing). "
        "EXCLUDE paid Claude/OpenAI subs AND Google Cloud / Vertex AI $300 billing-account trials (Vijay's GCP billing is broken). "
        "TOP PRIORITY HUNT: Lesser-known / startup / indie Always-Free VPS, unlimited VPS, Oracle Cloud Always Free style generous compute, free KVM/NAT/container servers."
    )
    raw, provider = chief_orchestrate(
        DIRECTIVE_SYSTEM,
        packed_prompt,
        role="ultra",
        interactive=force,
        json_mode=True,
        max_tokens=900,
        temperature=0.2,
    )
    try:
        data = ai_engine._extract_json(raw)
        if not isinstance(data, dict) or not data:
            raise ValueError("empty directive")
    except Exception:
        data = {
            "priority_domains": ["agent_ai", "agent_cloud", "agent_grants"],
            "worker_queries": {},
            "rag_sort_weights": {"quality": 0.65, "recency": 0.25, "working_bonus": 0.10},
            "drop_noise_hints": ["comment below", "paid pro plan"],
            "executive_note": "Prioritizing fresh $0 AI/cloud credits and verified hackathons.",
        }
    jarvis_fast.save_directive(data, provider, ttl_hours=4)
    data["_provider"] = provider
    return data


def orchestrator_status() -> str:
    tel = jarvis_fast.get_fleet_telemetry()
    parts: list[str] = []
    if settings.GEMINI_API_KEY:
        parts.append(f"Live/Chief: Gemini 3.8 & 3.5 Flash ({tel.get('gemini_calls', 0)} today)")
    if settings.REQUESTY_API_KEY:
        parts.append(
            f"Cron Chief: Nemotron-3-Ultra ({tel['requesty_used']}/{tel['requesty_cap']})"
        )
    if settings.NVIDIA_NIM_API_KEY:
        parts.append(f"NIM ({tel.get('nim_calls', 0)})")
    parts.append("Batch: Groq Qwen 3.8 27B + CF 8B")
    return " · ".join(parts)
