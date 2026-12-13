from __future__ import annotations

import argparse
import asyncio
import re
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

import ai_engine
import db
from config import settings

SKIP_DOMAINS = {"x.com", "twitter.com", "pic.x.com", "pic.twitter.com", "pbs.twimg.com", "video.twimg.com"}
GATE_PATTERNS = (
    "verify you are human",
    "checking your browser",
    "cf-browser-verification",
    "recaptcha",
    "hcaptcha",
    "turnstile",
    "sign in with google",
    "continue with google",
)


def pick_offer_url(urls: list[str]) -> str | None:
    """Return the first external (non-X/Twitter media) URL from a bookmark."""
    for u in urls or []:
        try:
            host = urlparse(u).netloc.lower().lstrip("www.")
            if host and host not in SKIP_DOMAINS:
                return u
        except Exception:
            continue
    return None


def _html_to_clean_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "footer", "nav"]):
        tag.decompose()
    text = soup.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def _looks_gated(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in GATE_PATTERNS)


async def _fast_http_fetch(url: str) -> tuple[str | None, str]:
    """Stage 1 (~150ms): Fast HTTP fetch without launching a browser."""
    try:
        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=10.0,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                )
            },
        ) as client:
            resp = await client.get(url)
            final_url = str(resp.url)
            ctype = resp.headers.get("content-type", "").lower()
            if resp.status_code == 200 and "text/html" in ctype:
                text = _html_to_clean_text(resp.text)
                if len(text) >= 280 and not _looks_gated(text):
                    return text[:3000], final_url
            return None, final_url
    except Exception:
        return None, url


async def _playwright_fetch(url: str) -> tuple[str | None, str, bool]:
    """
    Stage 2: Headless Playwright using Vijay's persistent local Chromium profile
    (secondary Google account session). Blocks heavy assets for ~5x speed.
    Never attempts to bypass CAPTCHAs or bot gates—flags them as gated instead.
    """
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        return None, url, False

    profile_dir = settings.BROWSER_PROFILE_DIR
    profile_dir.mkdir(parents=True, exist_ok=True)

    async with async_playwright() as p:
        ctx = await p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=True,
            args=["--disable-blink-features=AutomationControlled"],
        )
        try:
            page = ctx.pages[0] if ctx.pages else await ctx.new_page()
            # Block heavy assets so verification completes in ~1-2s
            await page.route(
                "**/*",
                lambda route: route.abort()
                if route.request.resource_type in ("image", "media", "font", "stylesheet")
                else route.continue_(),
            )
            await page.goto(url, wait_until="domcontentloaded", timeout=15000)
            await page.wait_for_timeout(1200)
            final_url = page.url
            text = await page.inner_text("body")
            cleaned = re.sub(r"\s+", " ", text or "").strip()
            gated = _looks_gated(cleaned)
            return cleaned[:3000], final_url, gated
        except Exception:
            return None, url, False
        finally:
            await ctx.close()


async def _jina_reader_fetch(url: str) -> str | None:
    """Stage 1.5 ($0, zero-login): r.jina.ai converts JS/SPA pages to clean token-minimal Markdown."""
    try:
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=True) as client:
            resp = await client.get(
                f"https://r.jina.ai/{url}",
                headers={"Accept": "text/plain", "X-Return-Format": "text"},
            )
            if resp.status_code == 200:
                cleaned = re.sub(r"\s+", " ", resp.text or "").strip()
                if len(cleaned) >= 200 and not _looks_gated(cleaned):
                    return cleaned[:2600]
    except Exception:
        pass
    return None


async def inspect_url(url: str, offer_title: str) -> dict[str, Any]:
    """Four-stage inspect (Stage 0: RustScrapling native MD -> fast HTTP -> Jina Reader -> Playwright) + Groq verify."""
    import rscr_client

    text: str | None = None
    final_url = url
    gated = False

    # Stage 0 (~0.4-1.0s, 26.9MB RSS): RustScrapling native Markdown extraction (zero r.jina.ai limits!)
    if rscr_client.is_available():
        rscr_md = await rscr_client.fetch_url_markdown(url, max_chars=3000, timeout=11.0)
        if rscr_md and not _looks_gated(rscr_md):
            text = rscr_md

    if not text:
        text, final_url = await _fast_http_fetch(url)
    if not text:
        text = await _jina_reader_fetch(final_url)
    if not text:
        text, final_url, gated = await _playwright_fetch(final_url)

    if gated and (not text or len(text) < 400):
        return {
            "live_status": "gated",
            "page_summary": f"Login or verification gate detected at {final_url}. Open link manually to claim.",
            "deadline": None,
            "extra_steps": [f"Open {final_url} in your browser to sign in / claim"],
            "kg_triples": [("REQUIRES", "Manual Login/Verification")],
        }

    if not text:
        return {
            "live_status": "unverified",
            "page_summary": None,
            "deadline": None,
            "extra_steps": [],
            "kg_triples": [],
        }

    result = await asyncio.to_thread(ai_engine.verify_offer_page, offer_title, final_url, text)
    if gated and result["live_status"] == "active":
        result["live_status"] = "gated"
    return result


async def verify_bookmark_offer(bookmark: dict[str, Any]) -> dict[str, Any] | None:
    """Inspect a bookmark's offer URL and persist live status + KG updates in Neon."""
    url = pick_offer_url(bookmark.get("urls") or [])
    if not url:
        return None
    info = await inspect_url(url, bookmark.get("offer_title") or "Freebie Offer")
    if info["live_status"] == "unverified":
        return None
    return db.update_page_verification(
        bookmark["tweet_id"],
        live_status=info["live_status"],
        page_summary=info.get("page_summary"),
        deadline=info.get("deadline"),
        extra_steps=info.get("extra_steps"),
        kg_triples=info.get("kg_triples"),
    )


async def interactive_login(start_url: str = "https://accounts.google.com") -> None:
    """Open visible persistent Chromium so Vijay can log into his secondary Google account once."""
    from playwright.async_api import async_playwright

    profile_dir = settings.BROWSER_PROFILE_DIR
    profile_dir.mkdir(parents=True, exist_ok=True)
    print(f"Opening persistent browser profile at: {profile_dir}")
    print("Sign into your secondary Google account (and any sites you want), then close the browser window.")

    async with async_playwright() as p:
        ctx = await p.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=False,
        )
        page = ctx.pages[0] if ctx.pages else await ctx.new_page()
        await page.goto(start_url)
        try:
            await page.wait_for_event("close", timeout=0)
        except Exception:
            pass
        finally:
            await ctx.close()
    print("Session saved cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage Offer-Page Inspector & Secondary Google Profile Login")
    parser.add_argument("--login", action="store_true", help="Open visible browser to sign into your secondary Google account")
    parser.add_argument("--url", type=str, help="Test inspecting a single offer URL right now")
    args = parser.parse_args()

    if args.login:
        asyncio.run(interactive_login())
        return

    if args.url:
        res = asyncio.run(inspect_url(args.url, "Test Offer"))
        print(res)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
