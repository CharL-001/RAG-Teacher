# RAG Teacher Bot v3 — Setup Guide

## Architecture
```
Browser (HTML/JS)
    ↓  REST + SSE
FastAPI Backend (Python)
    ↓  LangGraph pipeline
Ollama (local LLM) + ChromaDB (vector store) + ElevenLabs (TTS)
```

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.10+ | `python --version` |
| Ollama | Latest | https://ollama.ai |
| Node.js | Not needed | Pure HTML frontend |
| ElevenLabs account | Optional | Falls back to browser TTS |

---

## Step 1 — Install Ollama + Pull Models

```bash
# Install Ollama
# macOS/Linux:
curl -fsSL https://ollama.ai/install.sh | sh

# Pull your preferred model(s):
ollama pull qwen2.5:7b        # Recommended for multilingual
ollama pull llama3.2:3b       # Faster, smaller
ollama pull mistral:7b        # Good all-rounder
ollama pull phi3:mini         # Very fast

# Start Ollama server
ollama serve
```

## Step 2 — Backend Setup

```bash
cd rag_teacher_v3/backend

# Create virtual environment
python -m venv .venv
source .venv/bin/activate    # Linux/Mac
# .venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Copy env file and edit
cp .env.example .env
# Edit .env: add your ELEVENLABS_API_KEY
nano .env
```

## Step 3 — Start Backend

```bash
cd rag_teacher_v3/backend
source .venv/bin/activate
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Backend will be at: http://localhost:8000
API docs at: http://localhost:8000/docs

## Step 4 — Open Frontend

```bash
# Simply open in browser — no build step needed
open rag_teacher_v3/frontend/index.html
# Or serve it:
cd rag_teacher_v3/frontend
python -m http.server 3000
# Then open: http://localhost:3000
```

## Step 5 — ElevenLabs Setup (for voice with mouth sync)

1. Sign up at https://elevenlabs.io (free tier: 10,000 chars/month)
2. Go to Profile → API Key → Copy key
3. Paste in `backend/.env`: `ELEVENLABS_API_KEY=your_key_here`
4. Optionally choose voice IDs from the ElevenLabs Voice Library:
   - Go to https://elevenlabs.io/voice-library
   - Find Hindi/Tamil/Telugu voices
   - Copy the voice ID from the URL
   - Update `ELEVENLABS_VOICE_IDS` in `app/core/config.py`

**Without ElevenLabs key**: The app automatically falls back to the 
browser's Web Speech API — voices still work, but no mouth-sync.

## Step 6 — Upload NCERT PDFs

1. Open the app in browser
2. Select Subject (Physics/Chemistry/Maths)
3. Select Class (10/11/12)
4. Click "📄 Upload NCERT PDF"
5. Wait for ingestion (images are extracted automatically!)
6. Ask questions — answers will include relevant NCERT figures

---

## What Happens During PDF Ingestion

```
PDF Upload
    → PyMuPDF extracts all text (page by page)
    → PyMuPDF extracts all images (>100px) → saved to /data/images/
    → Text split into 800-char chunks (RecursiveCharacterTextSplitter)
    → Each chunk embedded with HuggingFace MiniLM (runs locally)
    → Chunks + image metadata stored in ChromaDB
    → Background task — status polled every 3s
```

## What Happens During Q&A

```
Student question
    → LangGraph Node 1: Query rewrite (standalone, search-optimised)
    → LangGraph Node 2: Retrieve top-5 chunks from ChromaDB
    → LangGraph Node 3: Grade relevance (re-retrieve if poor match)
    → LangGraph Node 4: Generate answer (Ollama, streamed)
    → LangGraph Node 5: Link relevant NCERT images to answer sections
    → SSE stream to frontend: images first, then tokens one by one
    → ElevenLabs TTS: converts answer to audio + phoneme timestamps
    → Cartoon mouth syncs to phoneme timing
```

---

## Available API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | /api/chat | Streaming chat (SSE) |
| POST | /api/upload | Upload PDF for ingestion |
| GET | /api/upload/status/{name} | Check ingestion progress |
| GET | /api/documents | List all indexed documents |
| GET | /api/models | List available Ollama models |
| POST | /api/tts | ElevenLabs TTS + phonemes |
| POST | /api/tts/stream | Streaming audio |
| GET | /images/{filename} | Serve extracted NCERT images |

---

## Troubleshooting

**"Backend offline" status**
→ Run `uvicorn app.main:app --reload` in backend directory

**"Ollama offline" status**
→ Run `ollama serve` in a terminal

**No images in answers**
→ Ensure PDF was uploaded AND ingestion completed (watch upload status bar)
→ Try asking questions directly about figures: "Show me the diagram of..."

**ElevenLabs not working**
→ Check ELEVENLABS_API_KEY in .env
→ App falls back to browser TTS automatically

**Slow responses**
→ Use a smaller model: `ollama pull phi3:mini` then select it in UI
→ Or reduce CHUNK_SIZE in .env to 400

**ChromaDB errors on restart**
→ Delete `data/chroma/` folder and re-ingest PDFs

---

## Folder Structure

```
rag_teacher_v3/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app
│   │   ├── api/
│   │   │   ├── chat.py          # SSE streaming endpoint
│   │   │   ├── upload.py        # PDF upload + ingestion trigger
│   │   │   ├── models.py        # Ollama model listing
│   │   │   └── tts.py           # ElevenLabs TTS
│   │   ├── core/
│   │   │   └── config.py        # Settings from .env
│   │   └── services/
│   │       ├── rag_pipeline.py  # LangGraph RAG graph
│   │       └── tts_service.py   # ElevenLabs client
│   ├── ingestion/
│   │   └── pdf_ingestor.py      # PyMuPDF + ChromaDB ingestion
│   ├── data/
│   │   ├── chroma/              # ChromaDB persistent store
│   │   ├── images/              # Extracted NCERT images
│   │   └── uploads/             # Uploaded PDFs
│   ├── requirements.txt
│   └── .env                     # Your secrets (never commit!)
└── frontend/
    └── index.html               # Complete frontend (no build step!)
```
