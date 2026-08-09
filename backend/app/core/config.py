"""
Core configuration — reads from environment / .env
"""
from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # Ollama
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    DEFAULT_MODEL: str = "qwen2.5:7b"

    # ElevenLabs
    ELEVENLABS_API_KEY: str = ""
    ELEVENLABS_BASE_URL: str = "https://api.elevenlabs.io/v1"

    # Voice IDs per language (ElevenLabs multilingual v2 voices)
    # Replace with your actual voice IDs from ElevenLabs dashboard
    ELEVENLABS_VOICE_IDS: dict = {
        "en": "pNInz6obpgDQGcFmaJgB",   # English (Adam)
        "hi": "XB0fDUnXU5powFXDhCwa",   # Hindi voice
        "ta": "ThT5KcBeYPX3keUQqHPh",   # Tamil voice
        "te": "AZnzlk1XvdvUeBnXmlld",   # Telugu voice
        "kn": "D38z5RcWu1voky8WS1ja",   # Kannada voice
        "ml": "iP95p4xoKVk53GoZ742B",   # Malayalam voice
        "bn": "N2lVS1w4EtoT3dr4eOWO",   # Bengali voice
        "mr": "onwK4e9ZLuTAKqWW03F9",   # Marathi voice
        "gu": "pFZP5JQG7iQjIQuC4Bku",   # Gujarati voice
    }

    # ChromaDB
    CHROMA_PERSIST_DIR: str = "./data/chroma"
    CHROMA_COLLECTION: str = "ncert_docs"

    # HuggingFace embeddings model (runs locally)
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # PDF ingestion
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 100
    TOP_K_CHUNKS: int = 5

    # Image extraction
    IMAGES_DIR: str = "./data/images"
    MIN_IMAGE_SIZE: int = 100  # px — ignore tiny icons

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()
