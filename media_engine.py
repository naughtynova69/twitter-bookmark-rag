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


def analyze_image(img_bytes: bytes, caption: str = "") -> dict[str, str]:
    """Use Cloudflare Workers AI 24B Vision (@cf/mistralai/mistral-small-3.1-24b-instruct, $0) to read screenshots/photos."""
    if not settings.CLOUDFLARE_ACCOUNT_ID or not settings.CLOUDFLARE_API_TOKEN:
        raise RuntimeError("Cloudflare Vision requires CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN.")

    b64 = base64.b64encode(img_bytes).decode("ascii")
    prompt = (
        "Extract all important text, product/tool names, promo codes, URLs, or technical concepts from this image. "
        f"User's note: '{caption or 'Find matching freebies, tools, or info'}'.\n"
        'Return ONLY JSON: {"summary":"2-3 sentence description of image content + visible text/codes/URLs",'
        '"search_query":"3-7 focused search keywords for finding related bookmarks/deals"}'
    )
    r = httpx.post(
        f"https://api.cloudflare.com/client/v4/accounts/{settings.CLOUDFLARE_ACCOUNT_ID}/ai/v1/chat/completions",
        headers={"Authorization": f"Bearer {settings.CLOUDFLARE_API_TOKEN}"},
        json={
            "model": CF_VISION_MODEL,
            "max_tokens": 320,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
        },
        timeout=30.0,
    )
    r.raise_for_status()
    raw = ((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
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
    """Extract clean text from PDF or plain-text/code/JSON/CSV documents ($0, works on Vercel)."""
    low = (filename or "").lower()
    if low.endswith(".pdf"):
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
