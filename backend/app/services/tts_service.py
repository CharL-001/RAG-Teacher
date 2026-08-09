"""
ElevenLabs TTS Service
Generates audio + phoneme timestamps for mouth-sync animation.
Falls back to Web Speech API info if API key not set.
"""
import httpx
import json
import base64
from typing import Optional, Dict, Any, AsyncGenerator

from app.core.config import settings


# ══════════════════════════════════════════
#  VOICE SELECTION
# ══════════════════════════════════════════
def get_voice_id(language: str) -> str:
    return settings.ELEVENLABS_VOICE_IDS.get(language, settings.ELEVENLABS_VOICE_IDS["en"])


# ══════════════════════════════════════════
#  TTS WITH TIMING (for mouth sync)
# ══════════════════════════════════════════
async def synthesize_with_timestamps(
    text: str,
    language: str = "en",
    stability: float = 0.5,
    similarity_boost: float = 0.75,
) -> Dict[str, Any]:
    """
    Call ElevenLabs /v1/text-to-speech/{voice_id}/with-timestamps
    Returns: {audio_base64, phoneme_events: [{phoneme, time_ms}], duration_ms}

    The phoneme_events are used by the frontend to drive the mouth-open/close
    animation on the cartoon character in sync with speech.
    """
    if not settings.ELEVENLABS_API_KEY:
        return {
            "error": "ELEVENLABS_API_KEY not set",
            "fallback": True,
            "message": "Use Web Speech API fallback"
        }

    voice_id = get_voice_id(language)
    url = f"{settings.ELEVENLABS_BASE_URL}/text-to-speech/{voice_id}/with-timestamps"

    # Strip LaTeX and markdown for clean TTS
    clean_text = _clean_for_tts(text)

    headers = {
        "xi-api-key": settings.ELEVENLABS_API_KEY,
        "Content-Type": "application/json",
    }

    payload = {
        "text": clean_text,
        "model_id": "eleven_multilingual_v2",
        "voice_settings": {
            "stability": stability,
            "similarity_boost": similarity_boost,
            "style": 0.3,
            "use_speaker_boost": True,
        },
        "output_format": "mp3_44100_128",
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    # ElevenLabs returns audio as base64 + alignment data
    audio_b64 = data.get("audio_base64", "")
    alignment = data.get("alignment", {})

    # Build phoneme events from character alignment
    # {chars: [...], char_start_times_seconds: [...], char_durations_seconds: [...]}
    phoneme_events = _build_phoneme_events(alignment)

    return {
        "audio_base64": audio_b64,
        "content_type": "audio/mpeg",
        "phoneme_events": phoneme_events,
        "duration_ms": _estimate_duration(alignment),
        "language": language,
        "voice_id": voice_id,
    }


# ══════════════════════════════════════════
#  STREAMING TTS (for long responses)
# ══════════════════════════════════════════
async def synthesize_streaming(
    text: str,
    language: str = "en",
) -> AsyncGenerator[bytes, None]:
    """Stream audio bytes directly — for long answers."""
    if not settings.ELEVENLABS_API_KEY:
        return

    voice_id = get_voice_id(language)
    clean_text = _clean_for_tts(text)
    url = f"{settings.ELEVENLABS_BASE_URL}/text-to-speech/{voice_id}/stream"

    headers = {
        "xi-api-key": settings.ELEVENLABS_API_KEY,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }

    payload = {
        "text": clean_text,
        "model_id": "eleven_multilingual_v2",
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
        "output_format": "mp3_44100_128",
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes(chunk_size=4096):
                yield chunk


# ══════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════
def _clean_for_tts(text: str) -> str:
    """Remove LaTeX, markdown, and HTML for clean speech."""
    import re
    # Remove display math $$...$$
    text = re.sub(r'\$\$.*?\$\$', ' formula ', text, flags=re.DOTALL)
    # Remove inline math $...$
    text = re.sub(r'\$.*?\$', ' formula ', text)
    # Remove markdown bold/italic
    text = re.sub(r'\*{1,3}(.*?)\*{1,3}', r'\1', text)
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    # Remove section headers like "FORMULA:" "EXAMPLE:"
    text = re.sub(r'^(CONCEPT|FORMULA|EXAMPLE|REMEMBER|ENCOURAGEMENT):\s*', '', text, flags=re.MULTILINE)
    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Limit length for TTS (ElevenLabs has char limits per request)
    return text[:3000]


def _build_phoneme_events(alignment: dict) -> list:
    """
    Convert ElevenLabs alignment data to simplified mouth-sync events.
    Returns list of {time_ms, mouth_open} events.
    Vowels/open sounds → mouth_open=True; consonants → False.
    """
    chars = alignment.get("chars", [])
    starts = alignment.get("char_start_times_seconds", [])
    durations = alignment.get("char_durations_seconds", [])

    OPEN_SOUNDS = set("aeiouAEIOU ") | {"ah", "aa", "oh", "oo", "ee", "ay"}
    events = []

    for i, (char, start, dur) in enumerate(zip(chars, starts, durations)):
        events.append({
            "time_ms": int(start * 1000),
            "mouth_open": char.lower() in OPEN_SOUNDS,
            "char": char,
        })

    return events


def _estimate_duration(alignment: dict) -> int:
    """Estimate total audio duration in milliseconds."""
    starts = alignment.get("char_start_times_seconds", [])
    durations = alignment.get("char_durations_seconds", [])
    if starts and durations:
        last = starts[-1] + durations[-1]
        return int(last * 1000)
    return 0
