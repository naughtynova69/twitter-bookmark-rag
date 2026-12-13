from __future__ import annotations

import base64
import hashlib
import io
import re
from datetime import datetime, timezone
from typing import Any

import httpx

import ai_engine
import db
from config import settings

CF_VISION_MODEL = "@cf/mistralai/mistral-small-3.1-24b-instruct"
TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".json", ".csv", ".py", ".js", ".ts",
    ".tsx", ".jsx", ".html", ".css", ".yml", ".yaml", ".toml", ".sql", ".log", ".xml",
}


def download_telegram_file(file_id: str) -> tuple[bytes, str]:
    tok = settings.TELEGRAM_BOT_TOKEN
    with httpx.Client(timeout=25.0) as hc:
        meta = hc.get(f"https://api.telegram.org/bot{tok}/getFile", params={"file_id": file_id}).json()
        fpath = (meta.get("result") or {}).get("file_path")
        if not fpath:
            raise RuntimeError("Could not resolve Telegram file_path")
        data = hc.get(f"https://api.telegram.org/file/bot{tok}/{fpath}").content
        return data, fpath


def _gemini_multimodal(mime_type: str, data_bytes: bytes, prompt: str, max_tokens: int = 900) -> str:
    """Native Google AI Studio Gemini 2.5 Flash multimodal call ($0, no billing, reads images/PDFs/diagrams)."""
    if not settings.GEMINI_API_KEY:
        return ""
    import time
    import jarvis_fast

    t0 = time.perf_counter()
    b64 = base64.b64encode(data_bytes).decode("ascii")
    r = httpx.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{settings.GEMINI_MODEL}:generateContent",
        headers={"x-goog-api-key": settings.GEMINI_API_KEY},
        json={
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime_type, "data": b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.15, "maxOutputTokens": max_tokens},
        },
        timeout=35.0,
    )
    r.raise_for_status()
    cands = r.json().get("candidates") or []
    parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
    txt = "".join(str(p.get("text") or "") for p in parts).strip()
    if txt:
        jarvis_fast.record_api_call("gemini", settings.GEMINI_MODEL, latency_ms=int((time.perf_counter() - t0) * 1000))
    return txt


def analyze_image(img_bytes: bytes, caption: str = "") -> dict[str, str]:
    """
    4-Tier $0 Multimodal Vision:
    1) Primary: Google AI Studio gemini-2.5-flash (2.1s, native OCR/charts/1M ctx, 0 billing).
    2) Backup 1: Cloudflare Workers AI 24B Vision (@cf/mistralai/mistral-small-3.1-24b-instruct).
    3) Backup 2: NVIDIA NIM nemotron-3.5-super-vl-120b-a12b (2.3s, 120B MoE Vision).
    4) Backup 3: Requesty google/gemma-4-31b-it (budget-guarded).
    """
    import time
    import jarvis_fast

    b64 = base64.b64encode(img_bytes).decode("ascii")
    prompt = (
        "Extract all important text, product/tool names, promo codes, URLs, or technical concepts from this image. "
        f"User's note: '{caption or 'Find matching freebies, tools, or info'}'.\n"
        'Return ONLY JSON: {"summary":"2-3 sentence description of image content + visible text/codes/URLs",'
        '"search_query":"3-7 focused search keywords for finding related bookmarks/deals"}'
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ],
        }
    ]
    raw = ""
    if settings.GEMINI_API_KEY:
        try:
            raw = _gemini_multimodal("image/jpeg", img_bytes, prompt, max_tokens=500)
        except Exception:
            raw = ""

    if not raw and settings.CLOUDFLARE_ACCOUNT_ID and settings.CLOUDFLARE_API_TOKEN:
        t0 = time.perf_counter()
        try:
            r = httpx.post(
                f"https://api.cloudflare.com/client/v4/accounts/{settings.CLOUDFLARE_ACCOUNT_ID}/ai/v1/chat/completions",
                headers={"Authorization": f"Bearer {settings.CLOUDFLARE_API_TOKEN}"},
                json={"model": CF_VISION_MODEL, "max_tokens": 360, "temperature": 0.1, "messages": messages},
                timeout=30.0,
            )
            r.raise_for_status()
            raw = ((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            if raw:
                jarvis_fast.record_api_call("cloudflare", CF_VISION_MODEL, latency_ms=int((time.perf_counter() - t0) * 1000))
        except Exception:
            raw = ""

    if not raw and settings.NVIDIA_NIM_API_KEY:
        t_nim = time.perf_counter()
        try:
            r = httpx.post(
                f"{settings.NVIDIA_NIM_BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {settings.NVIDIA_NIM_API_KEY}"},
                json={"model": settings.NVIDIA_NIM_FAST_MODEL, "max_tokens": 500, "temperature": 0.1, "messages": messages},
                timeout=25.0,
            )
            r.raise_for_status()
            raw = ((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            if raw:
                jarvis_fast.record_api_call("nvidia_nim", settings.NVIDIA_NIM_FAST_MODEL, latency_ms=int((time.perf_counter() - t_nim) * 1000))
        except Exception:
            raw = ""

    if not raw and settings.REQUESTY_API_KEY:
        allowed, _ = jarvis_fast.can_use_requesty(interactive=True)
        if allowed:
            t1 = time.perf_counter()
            r = httpx.post(
                f"{settings.REQUESTY_BASE_URL}/chat/completions",
                headers={"Authorization": f"Bearer {settings.REQUESTY_API_KEY}"},
                json={"model": settings.REQUESTY_VISION_MODEL, "max_tokens": 750, "temperature": 0.1, "messages": messages},
                timeout=35.0,
            )
            r.raise_for_status()
            raw = ((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            jarvis_fast.record_api_call("requesty", settings.REQUESTY_VISION_MODEL, latency_ms=int((time.perf_counter() - t1) * 1000))

    if not raw:
        raise RuntimeError("No vision provider available (configure Cloudflare or Requesty key).")

    try:
        parsed = ai_engine._extract_json(raw)
        return {
            "summary": str(parsed.get("summary") or raw)[:700].strip(),
            "search_query": str(parsed.get("search_query") or caption or raw[:80])[:120].strip(),
        }
    except Exception:
        cleaned = re.sub(r"\s+", " ", raw).strip()
        return {"summary": cleaned[:700], "search_query": (caption or cleaned[:80]).strip()}


def extract_document_text(doc_bytes: bytes, filename: str) -> str:
    """
    Extract rich content from PDF or text/code/JSON/CSV documents ($0, works on Vercel):
    - PDFs <= 8 MB use native Google AI Studio gemini-2.5-flash (reads charts, tables, scanned pages, equations!).
    - Automatic pypdf fallback if Gemini is unavailable or PDF is larger.
    """
    low = (filename or "").lower()
    if low.endswith(".pdf"):
        if settings.GEMINI_API_KEY and len(doc_bytes) <= 8 * 1024 * 1024:
            try:
                g_txt = _gemini_multimodal(
                    "application/pdf",
                    doc_bytes,
                    "Extract a dense, structured summary of this PDF including key facts, numbers, tables, diagrams, URLs, promo codes, and technical takeaways (plain text, <=3500 chars).",
                    max_tokens=1200,
                )
                if g_txt and len(g_txt) > 40:
                    return g_txt[:4500]
            except Exception:
                pass

        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(doc_bytes))
        pages = []
        for page in reader.pages[:12]:
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(txt)
        return re.sub(r"\s+", " ", "\n".join(pages)).strip()[:4500]

    ext = "." + low.rsplit(".", 1)[-1] if "." in low else ""
    if ext in TEXT_EXTS or not ext:
        return re.sub(r"\s+", " ", doc_bytes.decode("utf-8", errors="replace")).strip()[:4500]

    raise ValueError(f"Unsupported file type '{filename}'. Supported: PDF, TXT, MD, CSV, JSON, code files.")


def save_upload_to_rag(title: str, content: str, kind: str = "document") -> str:
    """Store user-uploaded image/document extract in Neon RAG so Jarvis remembers it permanently."""
    hid = hashlib.sha1((title + content[:200]).encode("utf-8")).hexdigest()[:12]
    tid = f"up_{hid}"
    db.upsert_bookmark(
        {
            "tweet_id": tid,
            "author_handle": "vijay_upload",
            "author_name": f"Uploaded {kind.title()}",
            "text": content[:2500],
            "tweet_url": f"upload://{kind}/{title}",
            "urls": [],
            "created_at": datetime.now(timezone.utc),
            "is_freebie": False,
            "category": f"upload_{kind}",
            "offer_title": title[:90],
            "offer_summary": content[:220],
            "action_steps": [],
            "priority": "medium",
            "status": "none",
            "source": "user_upload",
            "worthwhile_score": 8,
            "personal_score": 8.0,
        }
    )
    return tid
