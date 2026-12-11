from __future__ import annotations

import asyncio
import io
import re
from typing import Any

import httpx

import ai_engine
from config import settings

JARVIS_VOICE = "en-GB-RyanNeural"  # Calm, articulate British male Jarvis voice ($0 via edge-tts)
DEFAULT_VOICE_RATE = "+50%"        # 1.5x brisk speed (adjustable anytime via /speed)


def _clean_for_speech(text: str, max_chars: int = 750) -> str:
    """Strip HTML tags, raw URLs, and emojis so Jarvis reads cleanly and naturally."""
    t = re.sub(r"<[^>]+>", " ", text or "")
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"[🔗🐦🛰💾⚡🔥🎯🎁🤖☁️🛡🔧📚🏆✉️🔎🗄🌐⭐✅🚫🔍📋📊🔄🎤🔊]+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > max_chars:
        cut = t[:max_chars].rsplit(".", 1)[0]
        t = (cut + ".") if len(cut) > 120 else t[:max_chars]
    return t


def transcribe_telegram_voice(file_id: str) -> str:
    """Download Telegram voice note (.ogg) and transcribe via Groq whisper-large-v3-turbo ($0)."""
    tok = settings.TELEGRAM_BOT_TOKEN
    with httpx.Client(timeout=20.0) as hc:
        meta = hc.get(f"https://api.telegram.org/bot{tok}/getFile", params={"file_id": file_id}).json()
        file_path = (meta.get("result") or {}).get("file_path")
        if not file_path:
            raise RuntimeError("Could not resolve Telegram voice file_path")
        audio_bytes = hc.get(f"https://api.telegram.org/file/bot{tok}/{file_path}").content

    client = ai_engine.get_llm_client()
    buf = io.BytesIO(audio_bytes)
    buf.name = "voice.ogg"
    transcript = client.audio.transcriptions.create(
        model="whisper-large-v3-turbo",
        file=buf,
        response_format="text",
    )
    return str(transcript or "").strip()


async def _tts_bytes(spoken_text: str, rate: str = DEFAULT_VOICE_RATE) -> bytes:
    import edge_tts

    comm = edge_tts.Communicate(spoken_text, voice=JARVIS_VOICE, rate=rate)
    chunks: list[bytes] = []
    async for msg in comm.stream():
        if msg["type"] == "audio":
            chunks.append(msg["data"])
    return b"".join(chunks)


def synthesize_jarvis_audio(html_text: str, rate: str = DEFAULT_VOICE_RATE) -> bytes | None:
    """Generate crisp British-butler Jarvis MP3 audio in memory ($0, no ffmpeg needed)."""
    spoken = _clean_for_speech(html_text)
    if not spoken:
        return None
    try:
        return asyncio.run(_tts_bytes(spoken, rate=rate))
    except Exception:
        return None


def send_jarvis_audio(chat_id: int | str, html_text: str, rate: str = DEFAULT_VOICE_RATE) -> bool:
    """Synthesize and send Jarvis's spoken briefing directly to Telegram."""
    mp3 = synthesize_jarvis_audio(html_text, rate=rate)
    if not mp3:
        return False
    tok = settings.TELEGRAM_BOT_TOKEN
    with httpx.Client(timeout=20.0) as hc:
        r = hc.post(
            f"https://api.telegram.org/bot{tok}/sendAudio",
            data={
                "chat_id": str(chat_id),
                "title": "Jarvis Voice Briefing",
                "performer": "J.A.R.V.I.S.",
            },
            files={"audio": ("jarvis_briefing.mp3", mp3, "audio/mpeg")},
        )
        return r.status_code == 200
