"""
Chat API Router
POST /api/chat — streaming SSE response with RAG + images
"""
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional

from app.services.rag_pipeline import stream_rag_response

router = APIRouter()


class ChatMessage(BaseModel):
    role: str   # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str
    model_name: str = "qwen2.5:7b"
    subject: str = "general"        # physics | chemistry | maths | general
    language: str = "en"            # en | hi | ta | te | kn | ml | bn | mr | gu
    class_level: int = 10           # 10 | 11 | 12
    history: List[ChatMessage] = []


@router.post("/chat")
async def chat(req: ChatRequest):
    """
    Streaming SSE endpoint.
    Client receives a stream of JSON events:
    - {"type": "images", "images": [...]}    — NCERT images relevant to the answer
    - {"type": "token", "text": "..."}       — streamed answer tokens
    - {"type": "done"}                       — end of stream
    """
    history = [m.dict() for m in req.history]

    return StreamingResponse(
        stream_rag_response(
            question=req.question,
            model_name=req.model_name,
            subject=req.subject,
            language=req.language,
            class_level=req.class_level,
            history=history,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )
