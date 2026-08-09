"""
PDF Upload Router
POST /api/upload — upload NCERT PDF → triggers ingestion pipeline
GET  /api/documents — list ingested documents
"""
from fastapi import APIRouter, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse
from pathlib import Path
import tempfile, shutil, asyncio

from ingestion.pdf_ingestor import ingest_pdf

router = APIRouter()

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Track ingestion status
ingestion_status: dict = {}


@router.post("/upload")
async def upload_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    subject: str = Form("general"),      # physics | chemistry | maths | general
    class_level: str = Form("10"),       # 10 | 11 | 12
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")

    # Save uploaded file
    safe_name = file.filename.replace(" ", "_").replace("/", "_")
    dest_path = UPLOAD_DIR / safe_name
    with dest_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    source_name = Path(safe_name).stem

    # Set initial status
    ingestion_status[source_name] = {"status": "processing", "progress": 0}

    # Run ingestion in background
    background_tasks.add_task(
        _run_ingestion,
        str(dest_path),
        source_name,
        subject,
        class_level,
    )

    return {
        "message": f"PDF '{file.filename}' uploaded. Ingestion started.",
        "source_name": source_name,
        "subject": subject,
        "class_level": class_level,
    }


async def _run_ingestion(pdf_path: str, source_name: str, subject: str, class_level: str):
    try:
        ingestion_status[source_name] = {"status": "processing", "progress": 50}
        result = await ingest_pdf(
            pdf_path=pdf_path,
            source_name=source_name,
            subject=subject,
            class_level=class_level,
        )
        ingestion_status[source_name] = {
            "status": "complete",
            "progress": 100,
            **result
        }
    except Exception as e:
        ingestion_status[source_name] = {
            "status": "error",
            "error": str(e)
        }


@router.get("/upload/status/{source_name}")
async def get_ingestion_status(source_name: str):
    return ingestion_status.get(source_name, {"status": "unknown"})


@router.get("/documents")
async def list_documents():
    return {"documents": list(ingestion_status.items())}
