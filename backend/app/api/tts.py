"""
TTS Router — ElevenLabs synthesis endpoint
POST /api/tts — returns audio + phoneme timestamps for mouth sync
"""
from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.services.tts_service import synthesize_with_timestamps, synthesize_streaming

router = APIRouter()


class TTSRequest(BaseModel):
    text: str
    language: str = "en"
    stability: float = 0.5
    similarity_boost: float = 0.75


class TTSStreamRequest(BaseModel):
    text: str
    language: str = "en"


@router.post("/tts")
async def tts(req: TTSRequest):
    """
    Returns audio as base64 + phoneme timing events for mouth sync.
    The frontend uses phoneme_events to drive the cartoon character's
    mouth animation frame-by-frame in sync with playback.
    """
    result = await synthesize_with_timestamps(
        text=req.text,
        language=req.language,
        stability=req.stability,
        similarity_boost=req.similarity_boost,
    )
    return JSONResponse(result)


@router.post("/tts/stream")
async def tts_stream(req: TTSStreamRequest):
    """Stream raw audio bytes — for long responses."""
    return StreamingResponse(
        synthesize_streaming(req.text, req.language),
        media_type="audio/mpeg",
        headers={"Content-Disposition": "inline"},
    )
