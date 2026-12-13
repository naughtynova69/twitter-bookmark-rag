from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jarvis_fast

BASE_DIR = Path(__file__).resolve().parent
_RSCR_BIN_CACHE: str | None = None
_RSCR_CHECKED = False


def find_rscr_binary() -> str | None:
    """Locate rustscrapling / rscr binary (env RSCR_BIN -> PATH -> local bin/). Returns None on Vercel."""
    global _RSCR_BIN_CACHE, _RSCR_CHECKED
    if _RSCR_CHECKED:
        return _RSCR_BIN_CACHE
    _RSCR_CHECKED = True

    env_bin = os.getenv("RSCR_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        _RSCR_BIN_CACHE = env_bin
        return _RSCR_BIN_CACHE

    for name in ("rscr", "rustscrapling", "rustscrapling.exe", "rscr.exe"):
        found = shutil.which(name)
        if found:
            _RSCR_BIN_CACHE = found
            return _RSCR_BIN_CACHE

    local_bin = BASE_DIR / "bin"
    if local_bin.is_dir():
        for pattern in ("rustscrapling.exe", "rscr.exe", "rustscrapling", "rscr"):
            matches = list(local_bin.rglob(pattern))
            if matches and matches[0].is_file():
                _RSCR_BIN_CACHE = str(matches[0])
                return _RSCR_BIN_CACHE

    return None


def is_available() -> bool:
    return find_rscr_binary() is not None


async def _run_rscr(args: list[str], *, stdin_text: str | None = None, timeout: float = 15.0) -> tuple[int, str]:
    exe = find_rscr_binary()
    if not exe:
        return -1, ""
    try:
        proc = await asyncio.create_subprocess_exec(
            exe,
            *args,
            stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        raw_out, _ = await asyncio.wait_for(
            proc.communicate(stdin_text.encode("utf-8") if stdin_text is not None else None),
            timeout=timeout,
        )
        return int(proc.returncode or 0), raw_out.decode("utf-8", errors="replace").strip()
    except Exception:
        return -1, ""


async def fetch_url_markdown(url: str, *, max_chars: int = 3200, timeout: float = 12.0) -> str | None:
    """
    Stage-0 native Rust page extraction (`rscr auto <url> --format md --no-input`):
    ~0.4-1.0s clean article Markdown (26.9 MB RSS, no r.jina.ai rate limits, no Chromium bloat).
    Returns None cleanly if rscr isn't installed or page needs fallback.
    """
    if not url or not is_available():
        return None
    rc, out = await _run_rscr(
        [
            "auto",
            url,
            "--format",
            "md",
            "--no-input",
            "--max-chars",
            str(max_chars),
            "--timeout",
            str(max(5, int(timeout - 2))),
            "--retries",
            "1",
            "--mirror",
        ],
        timeout=timeout,
    )
    if rc != 0 or not out or out.startswith('{"schema_version":'):
        return None
    cleaned = jarvis_fast.compress_text(out, max_chars=max_chars)
    return cleaned if len(cleaned) >= 180 else None


async def unroll_x_thread(tweet_url: str, *, timeout: float = 12.0) -> str | None:
    """
    100% Login-Free X Thread Unroller (`rscr x read <url> --unroll --format json`):
    Uses FxEmbed v2 -> v1 -> Syndication -> VxTwitter (0 X cookies!).
    Returns combined thread text if thread_count >= 2, else None.
    """
    if not tweet_url or not is_available():
        return None
    rc, out = await _run_rscr(
        [
            "x",
            "read",
            tweet_url,
            "--unroll",
            "--format",
            "json",
            "--no-input",
            "--no-wrap-untrusted",
            "--timeout",
            str(max(6, int(timeout - 2))),
        ],
        timeout=timeout,
    )
    if rc != 0 or not out:
        return None
    try:
        data = json.loads(out)
        thread = data.get("thread") or []
        if len(thread) <= 1:
            return None
        parts = [str(p.get("text") or "").strip() for p in thread if isinstance(p, dict) and p.get("text")]
        merged = "\n---\n".join(parts)
        return merged[:3200] if merged else None
    except Exception:
        return None


async def search_x_login_free(
    query: str,
    *,
    limit: int = 18,
    since_ymd: str | None = None,
    timeout: float = 16.0,
) -> list[dict[str, Any]]:
    """
    Login-free X search via RustScrapling (`rscr x search --format json --posts-only`):
    Uses optional RSCR_SEARCH_PROVIDER_URL (RustXNG/SearXNG) if configured + Nitter/FxEmbed fallback.
    Returns normalized Jarvis tweet dicts (or [] so callers fall back seamlessly to twikit).
    """
    if not query or not is_available():
        return []
    # Strip X-specific operators that Nitter/search engines choke on
    clean_q = re.sub(r"\b(?:min_faves:\d+|lang:\w+|since:\S+|-\w+)\b", " ", query)
    clean_q = re.sub(r"\s+", " ", clean_q).strip()[:160]
    if not clean_q:
        return []

    args = [
        "x",
        "search",
        clean_q,
        "--format",
        "json",
        "--posts-only",
        "--limit",
        str(limit),
        "--sort",
        "recent",
        "--allow-empty",
        "--no-input",
        "--no-wrap-untrusted",
        "--timeout",
        str(max(6, int(timeout - 3))),
    ]
    if since_ymd:
        args.extend(["--since", since_ymd])
    provider_url = os.getenv("RSCR_SEARCH_PROVIDER_URL", "").strip()
    if provider_url:
        args.extend(["--provider-url", provider_url, "--broad"])

    rc, out = await _run_rscr(args, timeout=timeout)
    if rc != 0 or not out:
        return []
    try:
        data = json.loads(out)
        results = data.get("results") or []
    except Exception:
        return []

    items: list[dict[str, Any]] = []
    for p in results:
        if not isinstance(p, dict):
            continue
        tid = str(p.get("id") or "").strip()
        txt = str(p.get("text") or "").strip()
        if not tid or not txt:
            continue
        handle = str(p.get("author_handle") or "unknown").lstrip("@")
        url = str(p.get("url") or f"https://x.com/{handle}/status/{tid}")
        raw_dt = str(p.get("created_at") or "")
        try:
            created_ts = datetime.fromisoformat(raw_dt.replace("Z", "+00:00")) if raw_dt else datetime.now(timezone.utc)
        except Exception:
            created_ts = datetime.now(timezone.utc)
        urls = re.findall(r"https?://[^\s)\]>\"']+", txt)
        items.append(
            {
                "tweet_id": tid,
                "author_handle": handle,
                "author_name": str(p.get("author_name") or handle),
                "text": txt,
                "tweet_url": url,
                "urls": urls,
                "created_at": created_ts,
                "likes": int(p.get("likes") or 0),
            }
        )
    return items
