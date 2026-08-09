"""
PDF Ingestion Pipeline
Extracts text chunks + images from uploaded NCERT PDFs.
Stores everything in ChromaDB with rich metadata.
"""
import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Dict, Any
from uuid import uuid4
import shutil, json, re

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import settings


# ══════════════════════════════════════════
#  IMAGE EXTRACTION
# ══════════════════════════════════════════
def extract_images_from_pdf(
    pdf_path: str,
    output_dir: str,
    source_name: str,
    subject: str,
    class_level: str,
) -> List[Dict[str, Any]]:
    """
    Extract all images > MIN_IMAGE_SIZE from a PDF.
    Returns list of image metadata dicts.
    """
    images_dir = Path(output_dir)
    images_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    image_records = []

    for page_num, page in enumerate(doc, start=1):
        image_list = page.get_images(full=True)

        for img_index, img_info in enumerate(image_list):
            xref = img_info[0]
            base_image = doc.extract_image(xref)

            width = base_image.get("width", 0)
            height = base_image.get("height", 0)
            if width < settings.MIN_IMAGE_SIZE or height < settings.MIN_IMAGE_SIZE:
                continue  # skip tiny icons

            ext = base_image["ext"]
            img_data = base_image["image"]

            img_filename = f"{source_name}_p{page_num}_img{img_index}.{ext}"
            img_path = images_dir / img_filename
            img_path.write_bytes(img_data)

            # Try to find nearby text for caption
            blocks = page.get_text("blocks")
            nearby_text = ""
            for block in blocks:
                if block[6] == 0:  # text block
                    nearby_text = block[4][:200].replace("\n", " ")
                    break

            image_records.append({
                "path": f"/images/{img_filename}",
                "filename": img_filename,
                "page": page_num,
                "source": source_name,
                "subject": subject,
                "class": class_level,
                "caption": nearby_text.strip(),
                "width": width,
                "height": height,
                "alt": f"Figure from {source_name} page {page_num}",
            })

    doc.close()
    return image_records


# ══════════════════════════════════════════
#  TEXT EXTRACTION + CHUNKING
# ══════════════════════════════════════════
def extract_text_chunks(
    pdf_path: str,
    source_name: str,
    subject: str,
    class_level: str,
    image_records: List[Dict],
) -> List[Document]:
    """
    Extract text from PDF and split into chunks.
    Each chunk gets metadata including nearby images on the same page.
    """
    doc = fitz.open(pdf_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", "!", "?", " "],
    )

    all_docs = []

    for page_num, page in enumerate(doc, start=1):
        raw_text = page.get_text("text")
        if not raw_text.strip():
            continue

        # Clean common PDF artifacts
        cleaned = re.sub(r'\s+', ' ', raw_text)
        cleaned = re.sub(r'(\w)-\n(\w)', r'\1\2', cleaned)

        # Images on this page
        page_images = [img for img in image_records if img["page"] == page_num]

        chunks = splitter.split_text(cleaned)
        for i, chunk in enumerate(chunks):
            all_docs.append(Document(
                page_content=chunk,
                metadata={
                    "source": source_name,
                    "page": page_num,
                    "chunk_index": i,
                    "subject": subject,
                    "class": class_level,
                    "images": page_images,  # images on the same page
                }
            ))

    doc.close()
    return all_docs


# ══════════════════════════════════════════
#  MAIN INGESTION FUNCTION
# ══════════════════════════════════════════
async def ingest_pdf(
    pdf_path: str,
    source_name: str,
    subject: str = "general",
    class_level: str = "10",
) -> Dict[str, Any]:
    """
    Full ingestion pipeline:
    1. Extract images → save to /data/images/
    2. Extract text → split into chunks
    3. Embed chunks → store in ChromaDB
    Returns summary stats.
    """
    print(f"[Ingestion] Starting: {source_name} | {subject} | Class {class_level}")

    # Step 1: Extract images
    print("[Ingestion] Extracting images...")
    image_records = extract_images_from_pdf(
        pdf_path=pdf_path,
        output_dir=settings.IMAGES_DIR,
        source_name=source_name,
        subject=subject,
        class_level=class_level,
    )
    print(f"[Ingestion] Extracted {len(image_records)} images")

    # Step 2: Extract text chunks
    print("[Ingestion] Extracting and chunking text...")
    documents = extract_text_chunks(
        pdf_path=pdf_path,
        source_name=source_name,
        subject=subject,
        class_level=class_level,
        image_records=image_records,
    )
    print(f"[Ingestion] Created {len(documents)} text chunks")

    # Step 3: Embed and store
    print("[Ingestion] Embedding and storing in ChromaDB...")
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Store image metadata separately (as JSON docs for retrieval)
    image_docs = [
        Document(
            page_content=f"Figure: {img['caption']} [Page {img['page']}]",
            metadata={**img, "doc_type": "image_metadata", "subject": subject, "class": class_level}
        )
        for img in image_records if img.get("caption")
    ]

    all_docs = documents + image_docs

    vectorstore = Chroma(
        collection_name=settings.CHROMA_COLLECTION,
        embedding_function=embeddings,
        persist_directory=settings.CHROMA_PERSIST_DIR,
    )

    # Add in batches to avoid memory issues
    BATCH_SIZE = 50
    for i in range(0, len(all_docs), BATCH_SIZE):
        batch = all_docs[i:i+BATCH_SIZE]
        vectorstore.add_documents(batch)

    vectorstore.persist()
    print("[Ingestion] Done!")

    return {
        "source": source_name,
        "subject": subject,
        "class_level": class_level,
        "chunks_stored": len(documents),
        "images_extracted": len(image_records),
        "total_docs": len(all_docs),
    }
