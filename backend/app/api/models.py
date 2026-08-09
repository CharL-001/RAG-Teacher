"""
Models Router — list available Ollama models
"""
from fastapi import APIRouter
import httpx
from app.core.config import settings

router = APIRouter()

@router.get("/models")
async def list_models():
    """List all locally available Ollama models."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.OLLAMA_BASE_URL}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            models = [m["name"] for m in data.get("models", [])]
            return {"models": models, "default": settings.DEFAULT_MODEL}
    except Exception as e:
        return {
            "models": [settings.DEFAULT_MODEL],
            "default": settings.DEFAULT_MODEL,
            "error": str(e)
        }
