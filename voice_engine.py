from __future__ import annotations

import asyncio
import base64
import io
import re
import time
import wave
from typing import Any

import httpx

import ai_engine
import jarvis_fast
from config import settings

# Primary Studio-Grade $0 Voice Stack (zero ffmpeg, Vercel-native)
# STT: Google gemini-3.5-transcribe (2.8s) -> Groq whisper-large-v3
# TTS: Groq Orpheus v1 English (2.1s, 3.8x faster!) -> Gemini 3.8 Flash-Lite TTS -> edge-tts
GROQ_TTS_MODEL = "canopylabs/orpheus-v1-english"
GROQ_JARVIS_VOICE = "daniel"  # Refined, articulate male Jarvis voice (2.3s on Groq LPU)
GEMINI_STT_MODEL = "gemini-3.5-transcribe"
GEMINI_TTS_PRIMARY = "gemini-3.8-flash-lite-tts"
GEMINI_TTS_FALLBACK = "gemini-3.1-flash-tts-preview"
GEMINI_JARVIS_VOICE = "Charon"

# Ultimate fallback (edge-tts)
EDGE_JARVIS_VOICE = "en-GB-RyanNeural"
DEFAULT_VOICE_RATE = "+20%"

_SWE_VOCAB_HINT = (
    "Jarvis, Vijay, PocketRadix, VPS, ARM, Oracle Cloud, Firebase Spark, Groq, Gemini, "
    "pgvector, Neon, GitHub, Cloudflare, Requesty, NVIDIA NIM, Nemotron, RustScrapling, Telegram, API credits."
)


def _clean_for_speech(text: str, max_chars: int = 700) -> str:
    """Strip HTML tags, raw URLs, markdown symbols, and emojis so Jarvis reads cleanly and naturally."""
    t = re.sub(r"<[^>]+>", " ", text or "")
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"[🔗🐦🛰💾⚡🔥🎯🎁🤖☁️🛡🔧📚🏆✉️🔎🗄🌐⭐✅🚫🔍📋📊🔄🎤🔊🧠•├└│]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > max_chars:
        cut = t[:max_chars].rsplit(".", 1)[0]
        t = (cut + ".") if len(cut) > 120 else t[:max_chars]
    return t


def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1, sampwidth: int = 2) -> bytes:
    """Wrap raw L16 PCM bytes from Gemini TTS into a standard WAV container in pure Python (0.1ms)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# STT: Primary Google `gemini-3.5-transcribe` -> Fallback Groq `whisper-large-v3`
# ---------------------------------------------------------------------------
def transcribe_telegram_voice(file_id: str) -> str:
    """
    2-Tier High-Accuracy STT ($0, handles Indian English + SWE/AI technical terms):
      1) Primary: Google AI Studio `gemini-3.5-transcribe` (native OGG/OPUS, context-aware!)
      2) Fallback: Groq `whisper-large-v3` (full v3 + custom technical vocabulary prompt)
    """
    tok = settings.TELEGRAM_BOT_TOKEN
    with httpx.Client(timeout=20.0) as hc:
        meta = hc.get(f"https://api.telegram.org/bot{tok}/getFile", params={"file_id": file_id}).json()
        file_path = (meta.get("result") or {}).get("file_path")
        if not file_path:
            raise RuntimeError("Could not resolve Telegram voice file_path")
        audio_bytes = hc.get(f"https://api.telegram.org/file/bot{tok}/{file_path}").content

    mime = "audio/ogg"
    low = file_path.lower()
    if low.endswith(".mp3"):
        mime = "audio/mpeg"
    elif low.endswith(".wav"):
        mime = "audio/wav"
    elif low.endswith(".m4a") or low.endswith(".mp4"):
        mime = "audio/mp4"

    # Tier 1: Google AI Studio gemini-3.5-transcribe
    if settings.GEMINI_API_KEY:
        t0 = time.perf_counter()
        try:
            b64 = base64.b64encode(audio_bytes).decode("ascii")
            r = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_STT_MODEL}:generateContent",
                headers={"x-goog-api-key": settings.GEMINI_API_KEY},
                json={
                    "contents": [
                        {
                            "parts": [
                                {
                                    "text": (
                                        "Transcribe this voice message verbatim and accurately. "
                                        f"Domain vocabulary: {_SWE_VOCAB_HINT} "
                                        "Output ONLY the exact spoken text with clean punctuation."
                                    )
                                },
                                {"inline_data": {"mime_type": mime, "data": b64}},
                            ]
                        }
                    ],
                    "generationConfig": {"temperature": 0.0, "maxOutputTokens": 350},
                },
                timeout=12.0,
            )
            r.raise_for_status()
            parts = ((r.json().get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
            txt = "".join(str(p.get("text") or "") for p in parts if not p.get("thought")).strip()
            if txt:
                jarvis_fast.record_api_call("gemini", GEMINI_STT_MODEL, latency_ms=int((time.perf_counter() - t0) * 1000))
                return txt
        except Exception:
            pass

    # Tier 2: Groq whisper-large-v3 (full v3 with SWE vocabulary hint -> turbo fallback)
    client = ai_engine.get_llm_client()
    for w_model in ("whisper-large-v3", "whisper-large-v3-turbo"):
        try:
            buf = io.BytesIO(audio_bytes)
            buf.name = file_path.rsplit("/", 1)[-1] or "voice.ogg"
            transcript = client.audio.transcriptions.create(
                model=w_model,
                file=buf,
                prompt=_SWE_VOCAB_HINT,
                response_format="text",
            )
            out = str(transcript or "").strip()
            if out:
                return out
        except Exception:
            continue
    raise RuntimeError("All STT providers failed to transcribe voice message.")


# ---------------------------------------------------------------------------
# TTS: Primary Groq Orpheus v1 (2.1s) -> Gemini 3.8/3.1 TTS -> edge-tts
# ---------------------------------------------------------------------------
def _groq_orpheus_wav(spoken_text: str) -> bytes | None:
    if not settings.LLM_API_KEY:
        return None
    t0 = time.perf_counter()
    try:
        r = httpx.post(
            f"{settings.LLM_BASE_URL}/audio/speech",
            headers={"Authorization": f"Bearer {settings.LLM_API_KEY}"},
            json={
                "model": GROQ_TTS_MODEL,
                "voice": GROQ_JARVIS_VOICE,
                "input": spoken_text[:500],
                "response_format": "wav",
            },
            timeout=10.0,
        )
        r.raise_for_status()
        if len(r.content) > 1000:
            jarvis_fast.record_api_call("groq", GROQ_TTS_MODEL, latency_ms=int((time.perf_counter() - t0) * 1000))
            return r.content
    except Exception:
        pass
    return None


def _gemini_tts_wav(spoken_text: str) -> bytes | None:
    if not settings.GEMINI_API_KEY:
        return None
    prompt = (
        "Read the following reply aloud at a crisp, natural 1.15x pace in a calm, articulate, "
        f"warm British butler tone like JARVIS (do not add extra words):\n\n{spoken_text}"
    )
    for model in (GEMINI_TTS_PRIMARY, GEMINI_TTS_FALLBACK):
        t0 = time.perf_counter()
        try:
            r = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": settings.GEMINI_API_KEY},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "responseModalities": ["AUDIO"],
                        "speechConfig": {
                            "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": GEMINI_JARVIS_VOICE}}
                        },
                    },
                },
                timeout=14.0,
            )
            r.raise_for_status()
            parts = ((r.json().get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
            inline = next((p.get("inlineData") for p in parts if p.get("inlineData")), None)
            if not inline or not inline.get("data"):
                continue
            raw_audio = base64.b64decode(inline["data"])
            mime = (inline.get("mimeType") or "").lower()
            jarvis_fast.record_api_call("gemini", model, latency_ms=int((time.perf_counter() - t0) * 1000))
            if "wav" in mime or raw_audio[:4] == b"RIFF":
                return raw_audio
            return _pcm_to_wav(raw_audio, sample_rate=24000)
        except Exception:
            continue
    return None


async def _edge_tts_mp3(spoken_text: str, rate: str = DEFAULT_VOICE_RATE) -> bytes:
    import edge_tts

    comm = edge_tts.Communicate(spoken_text, voice=EDGE_JARVIS_VOICE, rate=rate)
    chunks: list[bytes] = []
    async for msg in comm.stream():
        if msg["type"] == "audio":
            chunks.append(msg["data"])
    return b"".join(chunks)


def synthesize_jarvis_audio(html_text: str, rate: str = DEFAULT_VOICE_RATE) -> tuple[bytes, str, str] | None:
    """
    Generate studio-grade Jarvis voice audio in memory ($0, works on Vercel):
      1) Primary: Groq Orpheus v1 English (`daniel`, ~2.1s, 3.8x faster than Gemini TTS!)
      2) Backup 1: Google Gemini 3.8 / 3.1 Neural TTS (`Charon`)
      3) Backup 2: edge-tts (`en-GB-RyanNeural`)
    Returns (audio_bytes, filename, mime_type).
    """
    spoken = _clean_for_speech(html_text, max_chars=500)
    if not spoken:
        return None
    wav = _groq_orpheus_wav(spoken)
    if wav:
        return wav, "jarvis_briefing.wav", "audio/wav"
    wav = _gemini_tts_wav(spoken)
    if wav:
        return wav, "jarvis_briefing.wav", "audio/wav"
    try:
        mp3 = asyncio.run(_edge_tts_mp3(spoken, rate=rate))
        if mp3:
            return mp3, "jarvis_briefing.mp3", "audio/mpeg"
    except Exception:
        pass
    return None


def send_jarvis_audio(chat_id: int | str, html_text: str, rate: str = DEFAULT_VOICE_RATE) -> bool:
    """Synthesize and send Jarvis's studio-grade spoken briefing directly to Telegram."""
    res = synthesize_jarvis_audio(html_text, rate=rate)
    if not res:
        return False
    audio_bytes, filename, mime = res
    tok = settings.TELEGRAM_BOT_TOKEN
    with httpx.Client(timeout=25.0) as hc:
        r = hc.post(
            f"https://api.telegram.org/bot{tok}/sendAudio",
            data={
                "chat_id": str(chat_id),
                "title": "Jarvis Voice Briefing",
                "performer": "J.A.R.V.I.S.",
            },
            files={"audio": (filename, audio_bytes, mime)},
        )
        return r.status_code == 200
