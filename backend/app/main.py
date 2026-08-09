"""
RAG Teacher Bot v3 — FastAPI Backend
Handles: chat streaming, PDF ingestion, model listing, ElevenLabs TTS
"""
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn, os, json, asyncio
from pathlib import Path

from app.api.chat import router as chat_router
from app.api.upload import router as upload_router
from app.api.models import router as models_router
from app.api.tts import router as tts_router

app = FastAPI(
    title="RAG Teacher Bot v3",
    description="Local AI Teaching Assistant for CBSE/ICSE Class 10-12",
    version="3.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files: NCERT images extracted from PDFs ──
images_dir = Path("data/images")
images_dir.mkdir(parents=True, exist_ok=True)
app.mount("/images", StaticFiles(directory=str(images_dir)), name="images")

# ── Routers ──
app.include_router(chat_router, prefix="/api")
app.include_router(upload_router, prefix="/api")
app.include_router(models_router, prefix="/api")
app.include_router(tts_router, prefix="/api")

@app.get("/health")
async def health():
    return {"status": "ok", "version": "3.0.0"}

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
