from __future__ import annotations

import json
import logging
import re
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from openai import OpenAI, RateLimitError

from config import settings

logger = logging.getLogger("ai-engine")

_client: OpenAI | None = None
_embedder: Any = None

# Active 2026 Groq models (Qwen 3.8 27B primary for sharper judgment + automatic 429 resilience)
FAST_FALLBACKS = ("qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b")
SMART_FALLBACKS = ("qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b")


def get_llm_client() -> OpenAI:
    global _client
    if _client is None:
        if not settings.LLM_API_KEY:
            raise RuntimeError(
                "LLM_API_KEY is not set in .env (get a free Groq key at https://console.groq.com/keys)"
            )
        _client = OpenAI(
            base_url=settings.LLM_BASE_URL,
            api_key=settings.LLM_API_KEY,
            timeout=45.0,
            max_retries=1,
        )
    return _client


def embed_text(text: str) -> list[float] | None:
    """
    384-dim semantic vector embedding ($0, works on Vercel & GitHub Actions):
    1) Primary: Cloudflare Workers AI @cf/baai/bge-small-en-v1.5 (~60ms HTTP, 0 Requesty calls).
    2) Fallback: Local ONNX fastembed if installed.
    """
    if not settings.USE_EMBEDDINGS:
        return None
    try:
        import orchestrator

        cf_vec = orchestrator.embed_text_cloudflare(text)
        if cf_vec is not None:
            return cf_vec
    except Exception:
        pass
    global _embedder
    try:
        if _embedder is None:
            from fastembed import TextEmbedding

            _embedder = TextEmbedding("BAAI/bge-small-en-v1.5")
        vec = next(_embedder.embed([text]))
        return [float(x) for x in vec]
    except Exception:
        return None


def _clean_url(url: str) -> str:
    """Strip noisy tracking query params to save tokens."""
    try:
        parts = urlsplit(url)
        return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    except Exception:
        return url


def _compact_text(text: str, limit: int = 420) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    return cleaned[:limit] + ("…" if len(cleaned) > limit else "")


def _chat(
    system_prompt: str,
    user_prompt: str,
    *,
    tier: str = "smart",
    temperature: float = 0.2,
    json_mode: bool = False,
    max_tokens: int = 900,
    timeout_s: float = 12.0,
) -> str:
    """
    Resilient multi-provider chat helper:
    1) Primary: Groq (with automatic model fallback on 429/errors).
    2) Fallback #1: NVIDIA NIM Nemotron-3.5-Lightning-30B (~0.7s, ~40 RPM, no fixed daily RPD cap!).
    3) Fallback #2: Cloudflare Workers AI 8B (10,000 free Neurons/day).
    """
    last_err: Exception | None = None
    if settings.LLM_API_KEY:
        client = get_llm_client()
        primary = settings.LLM_FAST_MODEL if tier == "fast" else settings.LLM_MODEL
        pool = FAST_FALLBACKS if tier == "fast" else SMART_FALLBACKS
        models = [primary] + [m for m in pool if m != primary]

        for idx, model in enumerate(models):
            kwargs: dict[str, Any] = {
                "model": model,
                "temperature": max(temperature, 1e-4),
                "max_completion_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if "gpt-oss" in model:
                kwargs["reasoning_effort"] = "low"
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                resp = client.chat.completions.create(**kwargs, timeout=timeout_s)
                content = (resp.choices[0].message.content or "").strip()
                if content:
                    return content
            except RateLimitError as exc:
                last_err = exc
                if idx < len(models) - 1:
                    time.sleep(0.35 * (idx + 1))
                continue
            except Exception as exc:
                last_err = exc
                continue

    # Fallback #1: NVIDIA NIM Nemotron-3.5-Lightning-30B (~0.7s, ~40 RPM, no 100 RPD cap!)
    try:
        import orchestrator

        nim_hit = orchestrator.nim_chat(
            system_prompt,
            user_prompt,
            model=settings.NVIDIA_NIM_FAST_MODEL,
            json_mode=json_mode,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=False,
            timeout_s=min(timeout_s, 8.0),
        )
        if nim_hit is not None:
            return nim_hit[0]
    except Exception as exc:
        last_err = exc

    # Fallback #2: Cloudflare Workers AI (10,000 free Neurons/day)
    try:
        import orchestrator

        cf = orchestrator._get_cloudflare_client()
        if cf is not None:
            cf_kwargs: dict[str, Any] = {
                "model": settings.CLOUDFLARE_MODEL,
                "temperature": max(temperature, 0.05),
                "max_tokens": min(max_tokens, 1000),
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if json_mode:
                cf_kwargs["response_format"] = {"type": "json_object"}
            resp = cf.chat.completions.create(**cf_kwargs, timeout=min(timeout_s, 8.0))
            content = (resp.choices[0].message.content or "").strip()
            if content:
                return content
    except Exception as exc:
        last_err = exc
    raise RuntimeError(f"All Groq + NVIDIA NIM + Cloudflare fallbacks failed: {last_err}")


def _extract_json(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def _parse_kg_triples(raw_kg: Any) -> list[tuple[str, str]]:
    triples: list[tuple[str, str]] = []
    if not isinstance(raw_kg, list):
        return triples
    for item in raw_kg[:6]:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            rel = str(item[0]).strip().upper()
            val = str(item[1]).strip()
            if rel in ("PROVIDES", "REQUIRES", "HOSTED_ON", "MENTIONS") and val:
                triples.append((rel, val))
    return triples


# Static cached system prompt: extracts BOTH freebie task AND Knowledge Graph triples in ONE pass
BATCH_ANALYZE_SYSTEM = (
    "Classify X/Twitter bookmarks for Vijay to spot FREEBIES (free credits, pro plans, courses, giveaways, "
    "promo codes, free tools, waitlists, airdrops requiring action) AND extract Knowledge Graph edges.\n"
    'Return ONLY JSON: {"items":[{"id":"<tweet_id>","f":bool,"c":"freebie|course|tool|credits|giveaway|article|general",'
    '"t":"4-9 word title","s":"1-sentence summary","steps":["short step"],"d":"deadline or null","p":"high|medium|low",'
    '"kg":[["PROVIDES|REQUIRES|HOSTED_ON|MENTIONS","short entity"]]}]}\n'
    "Rules:\n"
    "- f=true ONLY if something free can be claimed/unlocked. p=high if deadline, limited spots, or high-value credits/pro plan.\n"
    "- If not a freebie: f=false, steps=[], d=null, p=low, kg=1-2 MENTIONS/HOSTED_ON entities.\n"
    "- For freebies: include 2-5 concise kg edges (e.g. ['PROVIDES','$100 GPU Credits'], ['REQUIRES','GitHub Student'], ['HOSTED_ON','Vercel'])."
)


def _normalize_item(raw_item: dict[str, Any], fallback_text: str) -> dict[str, Any]:
    is_freebie = bool(raw_item.get("f", raw_item.get("is_freebie", False)))
    steps = raw_item.get("steps", raw_item.get("action_steps")) or []
    if isinstance(steps, str):
        steps = [steps]
    priority = str(raw_item.get("p", raw_item.get("priority")) or "low").lower()
    if priority not in ("high", "medium", "low"):
        priority = "low"
    deadline = raw_item.get("d", raw_item.get("deadline"))
    if deadline in ("", "null", "None", None):
        deadline = None
    return {
        "is_freebie": is_freebie,
        "category": str(raw_item.get("c", raw_item.get("category")) or "general").lower(),
        "offer_title": str(raw_item.get("t", raw_item.get("offer_title")) or _compact_text(fallback_text, 60)).strip(),
        "offer_summary": str(raw_item.get("s", raw_item.get("offer_summary")) or _compact_text(fallback_text, 160)).strip(),
        "action_steps": [str(x).strip() for x in steps if str(x).strip()],
        "deadline": str(deadline).strip() if deadline else None,
        "priority": priority,
        "status": "todo" if is_freebie else "none",
        "kg_triples": _parse_kg_triples(raw_item.get("kg")),
    }


def _fallback_item(text: str) -> dict[str, Any]:
    return {
        "is_freebie": False,
        "category": "general",
        "offer_title": _compact_text(text, 60),
        "offer_summary": _compact_text(text, 160),
        "action_steps": [],
        "deadline": None,
        "priority": "low",
        "status": "none",
        "kg_triples": [],
    }


def analyze_bookmarks_batch(tweets: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Single-pass batch extraction of freebie metadata + Knowledge Graph triples (10x fewer calls)."""
    if not tweets:
        return {}

    chunk_size = max(1, min(settings.BATCH_SIZE, 10))
    results: dict[str, dict[str, Any]] = {}

    for i in range(0, len(tweets), chunk_size):
        chunk = tweets[i : i + chunk_size]
        compact_payload = [
            {
                "id": t["tweet_id"],
                "by": t.get("author_handle", "unknown"),
                "txt": _compact_text(t.get("text", ""), 420),
                "urls": [_clean_url(u) for u in (t.get("urls") or [])[:3]],
                "replies": [
                    f"@{c.get('author','?')}: {_compact_text(c.get('text',''), 140)}"
                    for c in (t.get("top_comments") or [])[:3]
                ],
            }
            for t in chunk
        ]
        user_msg = json.dumps(compact_payload, ensure_ascii=False, separators=(",", ":"))
        max_out = min(2800, 260 * len(chunk) + 400)

        try:
            raw = _chat(
                BATCH_ANALYZE_SYSTEM,
                user_msg,
                tier="fast",
                temperature=0.1,
                json_mode=True,
                max_tokens=max_out,
            )
            parsed = _extract_json(raw)
            items = parsed.get("items") or []
            by_id = {str(it.get("id")): it for it in items if isinstance(it, dict) and it.get("id")}
            for t in chunk:
                tid = t["tweet_id"]
                results[tid] = (
                    _normalize_item(by_id[tid], t.get("text", ""))
                    if tid in by_id
                    else _fallback_item(t.get("text", ""))
                )
        except Exception as exc:
            logger.warning("Batch analysis failed, using fallback: %s", exc)
            for t in chunk:
                results[t["tweet_id"]] = _fallback_item(t.get("text", ""))

    return results


def analyze_bookmark(author_handle: str, text: str, urls: list[str]) -> dict[str, Any]:
    res = analyze_bookmarks_batch(
        [{"tweet_id": "single", "author_handle": author_handle, "text": text, "urls": urls}]
    )
    return res["single"]


VERIFY_PAGE_SYSTEM = (
    "You inspect a live landing page linked from a freebie tweet.\n"
    'Return ONLY JSON: {"live_status":"active|expired|waitlist|gated","page_summary":"1-sentence factual status",'
    '"deadline":"exact deadline if shown else null","extra_steps":["extra claim step if any"],'
    '"kg":[["REQUIRES|PROVIDES|HOSTED_ON","short entity"]]}'
)


def verify_offer_page(offer_title: str, url: str, page_text: str) -> dict[str, Any]:
    """Verify if a linked freebie offer is actually live, expired, waitlist, or login-gated."""
    user_msg = (
        f"Offer: {offer_title}\n"
        f"URL: {_clean_url(url)}\n"
        f"Page text:\n{_compact_text(page_text, 2200)}"
    )
    try:
        raw = _chat(
            VERIFY_PAGE_SYSTEM,
            user_msg,
            tier="fast",
            temperature=0.1,
            json_mode=True,
            max_tokens=700,
        )
        data = _extract_json(raw)
        live = str(data.get("live_status") or "active").lower()
        if live not in ("active", "expired", "waitlist", "gated"):
            live = "active"
        deadline = data.get("deadline")
        if deadline in ("", "null", "None", None):
            deadline = None
        steps = [str(s).strip() for s in (data.get("extra_steps") or []) if str(s).strip()]
        return {
            "live_status": live,
            "page_summary": str(data.get("page_summary") or "").strip()[:240] or None,
            "deadline": str(deadline).strip() if deadline else None,
            "extra_steps": steps[:4],
            "kg_triples": _parse_kg_triples(data.get("kg")),
        }
    except Exception as exc:
        logger.warning("Page verification LLM parse failed: %s", exc)
        return {
            "live_status": "unverified",
            "page_summary": None,
            "deadline": None,
            "extra_steps": [],
            "kg_triples": [],
        }


SCOUT_PROMPTS = {
    "timeline_deals": (
        "You are Vijay's STRICT Deal-Only Timeline Filter. Your ONLY job is to keep concrete, claimable $0 DEALS / FREEBIES / CREDITS / GRANTS.\n"
        "SET f=true AND score 8-10 ONLY IF the tweet provides an explicit, actionable offer Vijay can actually CLAIM right now:\n"
        "  1) Free AI/LLM/GPU API credits, free tokens, or $0-out-of-pocket promo codes/vouchers (or $1 refundable hold / debit card verification)\n"
        "  2) Always-free or startup/indie free VPS, free cloud tier (NOT GCP $300 billing), or generous free dev hosting\n"
        "  3) Free developer starter trials, giveaways, student/OSS perks, or hackathons/grants awarding free API tokens/compute/cash\n"
        "STRICTLY SET f=false AND score 0-3 (DROP!) for ALL non-deal tweets:\n"
        "  - Jokes, memes, quotes, personal opinions, hot takes, commentary, pricing breakdowns\n"
        "  - AI model announcements, benchmarks, coding agent comparisons, research papers, MCP demos, or GitHub repos WITHOUT a free credit/VPS/coupon/grant offer\n"
        "  - Paid-only subscriptions or discounts ($5/mo, % off), existing Claude Pro/ChatGPT Plus subscriber perks, GCP $300 billing trials\n"
        "  - Hiring posts, leaks, jailbreak scripts, browser games, wallpapers, crypto/airdrop engagement bait\n"
        'Return ONLY JSON: {"items":[{"id":"<tweet_id>","score":0-10,"f":bool,"c":"ai_credits|vps|cloud_credits|grant|coupon|freebie",'
        '"t":"4-9 word deal title","s":"1-sentence value + how to claim","steps":["claim step"],"d":"deadline or null","p":"high|medium|low",'
        '"kg":[["PROVIDES|REQUIRES|HOSTED_ON","short entity"]]}]}'
    ),
    "ai": (
        "You are Agent 1 (AI Freebies, API Credits & Frontier Free Tiers Hunter) for Vijay.\n"
        "Score 8-10 AND set f=true ONLY for concrete, claimable FREE AI value: free API/GPU credits, free inference endpoints, "
        "$0-out-of-pocket pro trials/coupons, student/dev credit packs, or zero-cost local/open LLM tools giving real free usage.\n"
        "STRICTLY score 0-4 (f=false) for pure hype threads, memes, benchmarks, paid subscriptions ($5/mo+), Claude/OpenAI paid-sub-only offers, and crypto scams.\n"
        'Return ONLY JSON: {"items":[{"id":"<tweet_id>","score":0-10,"f":bool,"c":"ai_credits|ai_tool|coupon",'
        '"t":"4-9 word title","s":"1-sentence takeaway","steps":["short step"],"d":"deadline or null","p":"high|medium|low",'
        '"kg":[["PROVIDES|REQUIRES|HOSTED_ON","short entity"]]}]}'
    ),
    "cloud": (
        "You are Agent 2 (VPS, Cloud & Hosting Deals Hunter) for Vijay.\n"
        "Score 8-10 AND set f=true ONLY for real Always-Free / startup / indie free VPS, KVM/NAT/ARM servers, $0 cloud credits "
        "(Oracle/Cloudflare/Vercel/Neon/Railway/Modal/Firebase Spark — EXCLUDE GCP $300 billing), free domains, or genuine free hosting tiers.\n"
        "Score 0-4 (f=false) for general DevOps articles, self-hosting discussions without a deal/free server, and overpriced hosting ads.\n"
        'Return ONLY JSON: {"items":[{"id":"<tweet_id>","score":0-10,"f":bool,"c":"vps|cloud_credits|hosting|domain",'
        '"t":"4-9 word title","s":"1-sentence deal summary","steps":["short step"],"d":"deadline or null","p":"high|medium|low",'
        '"kg":[["PROVIDES|REQUIRES|HOSTED_ON","short entity"]]}]}'
    ),
    "vpn": (
        "You are Agent 3 (VPN, Privacy & Network Deals Hunter) for Vijay.\n"
        "Score 8-10 AND set f=true ONLY for real free/promo VPN deals (Proton, Windscribe, Mullvad, Tailscale, Headscale, Cloudflare WARP, "
        "promo vouchers) or zero-cost self-hosted tunneling/privacy freebies.\n"
        "Score 0-4 (f=false) for generic privacy news, opinions, or shady/paid-only VPN ads.\n"
        'Return ONLY JSON: {"items":[{"id":"<tweet_id>","score":0-10,"f":bool,"c":"vpn|privacy|network|security",'
        '"t":"4-9 word title","s":"1-sentence summary","steps":["short step"],"d":"deadline or null","p":"high|medium|low",'
        '"kg":[["PROVIDES|REQUIRES|HOSTED_ON","short entity"]]}]}'
    ),
    "hw": (
        "You are Agent 4 (Hardware, IoT & Embedded Freebies/Deals Scout) for Vijay.\n"
        "Score 8-10 AND set f=true ONLY for real free dev-kits, hardware/PCB/GPU giveaways, student/research hardware grants, "
        "free CAD/firmware tools, or steep verified hardware/SBC discounts/freebies.\n"
        "Score 0-4 (f=false) for generic hardware news, showcase videos, or ordinary project blogs without a freebie/deal/grant.\n"
        'Return ONLY JSON: {"items":[{"id":"<tweet_id>","score":0-10,"f":bool,"c":"hardware|iot|robotics|embedded|gpu",'
        '"t":"4-9 word title","s":"1-sentence technical takeaway","steps":["short step"],"d":"deadline or null","p":"high|medium|low",'
        '"kg":[["PROVIDES|HOSTED_ON|MENTIONS","short entity"]]}]}'
    ),
    "learn": (
        "You are Agent 5 (Free SWE Courses, Fellowships & Dev Packs Scout) for Vijay.\n"
        "Score 8-10 AND set f=true ONLY for genuinely free top-tier courses (MIT/Stanford/CMU), free technical books, "
        "funded research fellowships/internships, or free student/developer license packs.\n"
        "Score 0-4 (f=false) for generic blog posts, paid courses without a 100%-free coupon, or shallow tips.\n"
        'Return ONLY JSON: {"items":[{"id":"<tweet_id>","score":0-10,"f":bool,"c":"course|systems|fellowship|book|swe",'
        '"t":"4-9 word title","s":"1-sentence takeaway","steps":["short step"],"d":"deadline or null","p":"high|medium|low",'
        '"kg":[["PROVIDES|HOSTED_ON|MENTIONS","short entity"]]}]}'
    ),
    "grants": (
        "You are Agent 6 (Token-Granting Hackathons & Research Grants Hunter) for Vijay (CS undergrad & part-time AI/systems researcher).\n"
        "ONLY score >= 8 AND set f=true if the hackathon or grant program EXPLICITLY provides free API tokens, GPU compute, cloud credits, or cash/hardware grants.\n"
        "STRICTLY score 0-3 (f=false) any hackathon or event that does NOT give free tokens, credits, or grants.\n"
        'Return ONLY JSON: {"items":[{"id":"<tweet_id>","score":0-10,"f":bool,"c":"hackathon|grant|research_credits",'
        '"t":"4-9 word title","s":"1-sentence summary of free tokens/credits provided","steps":["how to apply/claim"],'
        '"d":"deadline or null","p":"high|medium|low","kg":[["PROVIDES|REQUIRES|HOSTED_ON","short entity"]]}]}'
    ),
}


_LEARNED_RULES_CACHE: tuple[float, str] = (0.0, "")


def _get_learned_rules_patch() -> str:
    """Load self-evolved scoring rules from Neon `learned_rules` (cached 5 min, 0 extra latency)."""
    global _LEARNED_RULES_CACHE
    now = time.time()
    if now - _LEARNED_RULES_CACHE[0] < 300.0:
        return _LEARNED_RULES_CACHE[1]
    patch = ""
    try:
        import db

        with db.get_conn() as conn:
            row = conn.execute("SELECT prompt_patch FROM learned_rules WHERE id = 1").fetchone()
            if row and row.get("prompt_patch"):
                patch = "\n\nSELF-LEARNED RUBRIC FROM VIJAY'S REAL FEEDBACK:\n" + str(row["prompt_patch"]).strip()
    except Exception:
        patch = ""
    _LEARNED_RULES_CACHE = (now, patch)
    return patch


def score_scout_batch(tweets: list[dict[str, Any]], agent_role: str = "ai") -> dict[str, dict[str, Any]]:
    """Score & filter X discovery candidates in 1 batched Groq call; returns tweet_id -> scored dict."""
    if not tweets:
        return {}

    sys_prompt = SCOUT_PROMPTS.get(agent_role, SCOUT_PROMPTS["ai"]) + _get_learned_rules_patch()
    chunk_size = max(1, min(settings.BATCH_SIZE, 10))
    results: dict[str, dict[str, Any]] = {}

    for i in range(0, len(tweets), chunk_size):
        chunk = tweets[i : i + chunk_size]
        compact_payload = [
            {
                "id": t["tweet_id"],
                "by": t.get("author_handle", "unknown"),
                "likes": t.get("likes", 0),
                "txt": _compact_text(t.get("text", ""), 380),
                "urls": [_clean_url(u) for u in (t.get("urls") or [])[:2]],
            }
            for t in chunk
        ]
        user_msg = json.dumps(compact_payload, ensure_ascii=False, separators=(",", ":"))
        max_out = min(2800, 260 * len(chunk) + 400)
        try:
            raw = _chat(
                sys_prompt,
                user_msg,
                tier="fast",
                temperature=0.1,
                json_mode=True,
                max_tokens=max_out,
            )
            parsed = _extract_json(raw)
            items = parsed.get("items") or []
            by_id = {str(it.get("id")): it for it in items if isinstance(it, dict) and it.get("id")}
            for t in chunk:
                tid = t["tweet_id"]
                if tid in by_id:
                    norm = _normalize_item(by_id[tid], t.get("text", ""))
                    norm["worthwhile_score"] = max(0, min(10, int(by_id[tid].get("score", 0) or 0)))
                    results[tid] = norm
                else:
                    fb = _fallback_item(t.get("text", ""))
                    fb["worthwhile_score"] = 0
                    results[tid] = fb
        except Exception as exc:
            logger.warning("Scout batch scoring failed: %s", exc)
            for t in chunk:
                fb = _fallback_item(t.get("text", ""))
                fb["worthwhile_score"] = 0
                results[t["tweet_id"]] = fb

    return results


EXPAND_QUERY_SYSTEM = (
    "Expand a user's search query for a Twitter Bookmark + Tech Deals + Knowledge Graph RAG database (Exa-style neural expansion).\n"
    'Return ONLY JSON: {"keywords":"3-7 high-signal search keywords separated by OR","entities":["1-3 likely KG entity names"]}'
)


def expand_search_query(question: str) -> dict[str, Any]:
    """
    Ultra-low-latency query expansion (0 Requesty calls!):
    - Short 1-3 word queries skip LLM expansion entirely (0ms!).
    - Longer queries use Cloudflare 8B fast (~180ms) -> Groq 20B fallback.
    """
    words = [w for w in re.findall(r"[a-zA-Z0-9_+-]+", question or "") if len(w) > 1]
    if len(words) <= 3:
        return {"keywords": (question or "").strip(), "entities": words[:3]}
    try:
        import orchestrator

        raw, _ = orchestrator.orchestrator_chat(
            EXPAND_QUERY_SYSTEM,
            f"Query: {question[:180]}",
            json_mode=True,
            max_tokens=160,
        )
        data = _extract_json(raw)
        return {
            "keywords": str(data.get("keywords") or question).strip(),
            "entities": [str(e).strip() for e in (data.get("entities") or []) if str(e).strip()][:4],
        }
    except Exception:
        return {"keywords": question, "entities": []}


RAG_SYSTEM = (
    "You are JARVIS — Vijay's sharp, witty, genuinely helpful personal AI assistant (address him casually as 'Sir' only when natural — NEVER start every reply with 'Right away, Sir'!).\n"
    "CORE RULES (OBEY STRICTLY):\n"
    "1. ACTUALLY READ VIJAY'S EXACT MESSAGE FIRST and answer what he actually asked or said.\n"
    "2. If he is having a normal conversation, asking a general/technical/coding/strategy question, or following up on the previous turn: answer him directly in crisp, natural human prose — DO NOT dump random bookmarks!\n"
    "3. You may also receive optional 'Vault Evidence' from his saved X bookmarks/deals. ONLY cite items from Vault Evidence if they DIRECTLY answer his specific question. If the vault items are off-topic, stale, or empty, IGNORE them completely! If he explicitly asked for saved deals/bookmarks on a topic and none match, tell him honestly you found nothing saved for that yet and suggest `/web <topic>`.\n"
    "4. Match response length to the question: short greeting -> 1 sentence; specific question -> direct answer; deal hunt -> concise list of ONLY the genuinely matching items (with freshness like '3h ago' and direct URL).\n"
    "STRICT TELEGRAM HTML RULES:\n"
    "- NEVER use Markdown tables (|---|), <br>, ### headers, or **asterisks**.\n"
    "- Use ONLY <b>bold</b>, <i>italic</i>, <code>code</code>, emojis sparingly, and plain URLs.\n"
    "VIJAY'S PREFERENCES:\n"
    "- NEVER recommend Google Cloud / GCP $300 billing-account trials (his GCP billing is broken). Firebase Spark is fine.\n"
    "- Prioritize lesser-known/startup Always-Free VPS, Oracle Cloud Always Free ARM, $0-out-of-pocket AI coupons, and untried dev starter trials."
)


def _format_age(ts: Any) -> str:
    from datetime import datetime, timezone

    if not isinstance(ts, datetime):
        return "recent"
    now = datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    hrs = max(0, int((now - ts).total_seconds() // 3600))
    if hrs < 1:
        return "just now"
    if hrs < 24:
        return f"{hrs}h ago"
    return f"{hrs // 24}d ago"


def rag_answer(
    question: str,
    bookmarks: list[dict[str, Any]],
    graph_summary: str = "",
    profile_summary: str = "",
    *,
    deep: bool = False,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    from datetime import datetime, timezone
    import jarvis_fast

    has_history = bool(chat_history)
    # 1. Instant Neon Cache ONLY for stateless queries with matches (never serve stale canned replies in active chat!)
    top_ids = ",".join(str(b.get("tweet_id", "")) for b in bookmarks[:8])
    cache_scope = "rag_deep" if deep else "rag_live"
    cache_key_payload = f"{question}||{top_ids}"
    if not has_history and bookmarks:
        hit = jarvis_fast.cache_get(cache_scope, cache_key_payload)
        if hit:
            return hit[0]

    # 2. agy-fast Deterministic Compression (only for genuinely matched vault items)
    max_items = 15 if deep else 6
    if bookmarks:
        packed_items, comp_stats = jarvis_fast.compress_items_for_llm(
            bookmarks,
            max_items=max_items,
            text_budget=260 if deep else 210,
            include_comments=True,
        )
        saved_chars = max(0, comp_stats["raw_chars"] - comp_stats["compressed_chars"])
        # Zero-latency query-specific Knowledge Graph Micro-Subgraph from matched rows (0 extra DB queries!)
        kg_counter: dict[str, int] = {}
        for b in bookmarks[:max_items]:
            for fact in (b.get("kg_facts") or []):
                f_str = str(fact).strip()
                if f_str:
                    kg_counter[f_str] = kg_counter.get(f_str, 0) + 1
        top_kg = [k for k, _ in sorted(kg_counter.items(), key=lambda x: x[1], reverse=True)[:8]]
        kg_line = f"Matched Knowledge Graph Subgraph: {', '.join(top_kg)}\n" if top_kg else ""
        if graph_summary:
            kg_line += f"Vault Topology: {jarvis_fast.compress_text(graph_summary, 180)}\n"
        vault_section = (
            f"{kg_line}"
            f"Optional Vault Evidence ({comp_stats['items']} matches — USE ONLY IF DIRECTLY RELEVANT TO VIJAY'S MESSAGE):\n"
            f"{packed_items}"
        )
    else:
        saved_chars = 0
        vault_section = "Optional Vault Evidence: (No matching bookmarks/deals found in vault for this message.)"

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    header = f"Now: {now_str}\n"
    if profile_summary:
        header += f"Vijay's Profile: {jarvis_fast.compress_text(profile_summary, 200)}\n"
    if chat_history:
        hist_lines = [
            f"{'Vijay' if h['role'] == 'user' else 'Jarvis'}: {jarvis_fast.compress_text(h['content'], 260)}"
            for h in chat_history[-6:]
        ]
        header += "Recent Conversation:\n" + "\n".join(hist_lines) + "\n\n"

    prompt = f"{header}Vijay's Message: {question}\n\n{vault_section}"

    # 3. Tiered Model Routing:
    #    - deep=True  -> Gemini 3.8 Flash (5.5s, 1M ctx) -> NIM Nemotron-3-Ultra -> Requesty -> Groq
    #    - deep=False -> Gemini 3.5 Flash (2.0s, 1M ctx) -> Groq Qwen 3.8 27B / gpt-oss-120b
    import orchestrator

    if deep:
        ans, provider = orchestrator.chief_orchestrate(
            RAG_SYSTEM,
            prompt,
            role="ultra",
            interactive=True,
            json_mode=False,
            max_tokens=1300,
            temperature=0.25,
            saved_chars=saved_chars,
        )
    else:
        # Strict <6s live Telegram budget (Vercel Hobby 10s limit):
        # 1) Gemini 3.5 Flash (3.5s fail-fast) -> 2) NVIDIA NIM Lightning 30B (~0.7s, 40 RPM) -> 3) Groq/CF
        gem_hit = orchestrator.gemini_chat(
            RAG_SYSTEM,
            prompt,
            model=settings.GEMINI_MODEL,
            json_mode=False,
            max_tokens=1100,
            temperature=0.25,
            thinking_budget=0,
            saved_chars=saved_chars,
            timeout_s=3.5,
        )
        if gem_hit is not None:
            ans, provider = gem_hit
        else:
            nim_hit = orchestrator.nim_chat(
                RAG_SYSTEM,
                prompt,
                model=settings.NVIDIA_NIM_FAST_MODEL,
                json_mode=False,
                max_tokens=1100,
                temperature=0.25,
                enable_thinking=False,
                saved_chars=saved_chars,
                timeout_s=4.0,
            )
            if nim_hit is not None:
                ans, provider = nim_hit
            else:
                t0 = time.perf_counter()
                ans = _chat(
                    RAG_SYSTEM,
                    prompt,
                    tier="smart",
                    temperature=0.25,
                    max_tokens=1100,
                    timeout_s=4.5,
                )
                provider = f"groq:{settings.LLM_MODEL}"
                jarvis_fast.record_api_call(
                    "groq",
                    settings.LLM_MODEL,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    saved_chars=saved_chars,
                )

    if not has_history and bookmarks:
        ttl = 15 if any(k in question.lower() for k in ("latest", "today", "24h", "fresh")) else 60
        jarvis_fast.cache_set(cache_scope, cache_key_payload, ans, provider, ttl_minutes=ttl)
    return ans


DIGEST_SYSTEM = (
    "You are JARVIS — Vijay's personal AI assistant (address him as 'Sir').\n"
    "Write a calm, sharp, 100% human-structured briefing of his Top 10 priority offers.\n"
    "STRICT TELEGRAM HTML RULES:\n"
    "- NEVER use Markdown tables (|---|), <br>, ###, or **asterisks**. Use ONLY <b>bold</b>, <i>italic</i>, emojis, and plain URLs.\n"
    "- Open with a 1-line Jarvis greeting.\n"
    "- Group into <b>🔥 Priority — Act Soon</b> and <b>⚡ Worth Claiming Next</b>.\n"
    "- Each item: a clean 2–3 line human summary (what it is, quick action, deadline if any, and link).\n"
    "- End with a 1-line Jarvis wrap-up."
)


def build_reminder_digest(
    pending_tasks: list[dict[str, Any]],
    graph_summary: str = "",
    profile_summary: str = "",
) -> str:
    import jarvis_fast
    import orchestrator

    if not pending_tasks:
        return "You have no pending freebie tasks right now. All caught up!"

    packed, comp_stats = jarvis_fast.compress_items_for_llm(
        pending_tasks,
        max_items=20,
        text_budget=160,
        include_comments=False,
    )
    saved_chars = max(0, comp_stats["raw_chars"] - comp_stats["compressed_chars"])
    ctx = ""
    if profile_summary:
        ctx += f"Profile: {jarvis_fast.compress_text(profile_summary, 200)}\n"
    if graph_summary:
        ctx += f"KG: {jarvis_fast.compress_text(graph_summary, 200)}\n"

    try:
        ans, _ = orchestrator.chief_orchestrate(
            DIGEST_SYSTEM,
            f"{ctx}\nPending Offers ({comp_stats['items']} packed, {comp_stats['saved_pct']}% compressed):\n{packed}",
            role="ultra",
            interactive=False,
            json_mode=False,
            max_tokens=1200,
            temperature=0.25,
            saved_chars=saved_chars,
        )
        return ans
    except Exception:
        # Zero-crash deterministic fallback if all 5 LLM providers are simultaneously rate-limited
        lines = ["📋 <b>Jarvis Priority Digest (Direct Vault Fallback)</b>\n"]
        for idx, t in enumerate(pending_tasks[:10], 1):
            dl = f" · Deadline: {t['deadline']}" if t.get("deadline") else ""
            lines.append(f"<b>{idx}. {t.get('offer_title') or 'Freebie'}</b>{dl}\n🔗 {t['tweet_url']}")
        return "\n\n".join(lines)
