"""Document extraction, OCR (preserved), metadata-aware chunking, and ingestion."""

import logging
import mimetypes
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import requests
from dotenv import load_dotenv

from app.config import get_settings
from app.database import SessionLocal, init_db
from documents.models import Document, DocumentChunkRecord
from rag.vector_store import get_vector_store

load_dotenv()
logger = logging.getLogger(__name__)


# Extract text from PDF
def extract_text_from_pdf(file_path: str) -> str:
    doc = fitz.open(file_path)
    text = ""
    for page_number, page in enumerate(doc):
        page_text = page.get_text()
        if page_text:
            text += f"\n[Page {page_number+1}]\n"
            text += page_text
    return text


def extract_pages_from_pdf(file_path: str) -> List[Tuple[int, str]]:
    """Extract (page_number, text) pairs from a PDF for metadata-preserving chunking."""
    doc = fitz.open(file_path)
    pages: List[Tuple[int, str]] = []
    for page_number, page in enumerate(doc):
        page_text = page.get_text()
        if page_text and page_text.strip():
            pages.append((page_number + 1, page_text))
    return pages


# Extract text from image (via OCR microservice) -- PRESERVED AS REQUESTED
def extract_text_from_image(file_path):
    try:
        url = "https://ocr-microservice-02ej.onrender.com/api/ocr"

        if not os.path.exists(file_path):
            print("File not found:", file_path)
            return ""

        filename = os.path.basename(file_path)
        mime_type, _ = mimetypes.guess_type(file_path)
        mime_type = mime_type or "image/png"

        max_retries = 40
        delay = 3

        for attempt in range(max_retries):
            try:
                with open(file_path, "rb") as f:
                    files = {"file": (filename, f, mime_type)}
                    response = requests.post(url, files=files, timeout=120)

                print("Attempt:", attempt + 1, "Status:", response.status_code)

                if response.status_code == 200:
                    data = response.json()
                    return data.get("res", "")

            except requests.exceptions.RequestException as e:
                print("OCR not ready:", e)

            time.sleep(delay)

        print("OCR service did not wake in time")
        return ""

    except Exception as e:
        return "Please try again...!"


# Extract text from TXT
def extract_text_from_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def _recursive_split(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split text using LangChain RecursiveCharacterTextSplitter with clean fallback."""
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
        return splitter.split_text(text)
    except ImportError:
        chunks: List[str] = []
        start = 0
        step = max(1, chunk_size - overlap)
        while start < len(text):
            end = min(len(text), start + chunk_size)
            if end < len(text):
                split_at = max(text.rfind("\n", start, end), text.rfind(". ", start, end), text.rfind(" ", start, end))
                if split_at > start + (chunk_size // 3):
                    end = split_at + 1
            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= len(text):
                break
            start += step
        return chunks


# Chunk text
def chunk_text(text: str, chunk_size: Optional[int] = None, overlap: Optional[int] = None) -> List[str]:
    """Chunk text cleanly on paragraph/sentence boundaries."""
    settings = get_settings()
    size = chunk_size or settings.chunk_size
    ov = overlap if overlap is not None else settings.chunk_overlap
    raw_chunks = _recursive_split(text, size, ov)
    return [c.strip() for c in raw_chunks if len(c.strip()) > 20 and re.search(r"[a-zA-Z0-9]", c)]


def chunk_document_pages(
    pages: List[Tuple[Optional[int], str]],
    filename: str,
    chunk_size: Optional[int] = None,
    overlap: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Chunk per-page text while preserving filename, page_number, and chunk_index metadata."""
    chunk_records: List[Dict[str, Any]] = []
    idx = 0
    for page_num, page_text in pages:
        for piece in chunk_text(page_text, chunk_size=chunk_size, overlap=overlap):
            chunk_records.append(
                {
                    "text": piece,
                    "metadata": {
                        "filename": filename,
                        "page_number": page_num if page_num is not None else 1,
                        "chunk_index": idx,
                    },
                }
            )
            idx += 1
    return chunk_records


def _record_document_metadata(filename: str, file_type: str, records: List[Dict[str, Any]]) -> None:
    try:
        init_db()
        db = SessionLocal()
        try:
            doc = Document(title=filename, file_type=file_type, total_chunks=len(records))
            db.add(doc)
            db.flush()
            for rec in records:
                meta = rec["metadata"]
                db.add(
                    DocumentChunkRecord(
                        document_id=doc.id,
                        chunk_index=meta["chunk_index"],
                        page_number=meta.get("page_number"),
                        text=rec["text"],
                    )
                )
            db.commit()
        finally:
            db.close()
    except Exception as exc:
        logger.warning("Failed to record document metadata in SQL DB: %s", exc)


# Ingest document
def ingest_document(file_path: str, original_filename: Optional[str] = None) -> Dict[str, Any]:
    """Extract text (PDF/Image OCR/TXT), chunk with metadata, and persist to vector + SQL stores."""
    if not os.path.exists(file_path):
        return {"error": "File not found"}

    filename = original_filename or Path(file_path).name
    ext = Path(filename).suffix.lstrip(".").lower()

    if ext == "pdf":
        pages = extract_pages_from_pdf(file_path)
        text = "\n".join(p[1] for p in pages)
    elif ext in ["png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif", "gif", "ico", "heic"]:
        text = extract_text_from_image(file_path)
        pages = [(1, text)] if text else []
    elif ext == "txt":
        text = extract_text_from_txt(file_path)
        pages = [(1, text)] if text else []
    else:
        return {"error": "Unsupported file type"}

    if not text or not text.strip():
        return {"error": "No text extracted"}

    chunk_records = chunk_document_pages(pages, filename=filename)
    if not chunk_records:
        return {"error": "No valid text chunks extracted"}

    store = get_vector_store()
    store.add_documents(
        texts=[r["text"] for r in chunk_records],
        metadatas=[r["metadata"] for r in chunk_records],
    )
    _record_document_metadata(filename, ext, chunk_records)

    return {
        "status": "success",
        "filename": filename,
        "total_chunks": len(chunk_records),
    }
