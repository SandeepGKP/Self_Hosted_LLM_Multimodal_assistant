"""Document upload and OCR diagnostic endpoints."""

import logging
import os
import shutil
import traceback
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from sqlalchemy.orm import Session

from app.database import get_db
from documents.models import Document
from rag.document_util import ingest_document

logger = logging.getLogger(__name__)
router = APIRouter()

UPLOAD_DIR = "uploads/"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.get("/tesseract_view/")
async def test_tesseract_view():
    path = shutil.which("tesseract")
    return PlainTextResponse(f"Tesseract path: {path}")


@router.get("/")
async def list_documents(db: Session = Depends(get_db)):
    """List ingested documents tracked in the metadata database."""
    docs = db.query(Document).order_by(Document.uploaded_at.desc()).all()
    return {
        "documents": [
            {
                "id": doc.id,
                "title": doc.title,
                "file_type": doc.file_type,
                "total_chunks": doc.total_chunks,
                "uploaded_at": doc.uploaded_at.isoformat() if doc.uploaded_at else None,
            }
            for doc in docs
        ]
    }


# upload endpoint
@router.post("/upload/")
async def upload_document(file: UploadFile = File(...)):
    try:
        if not file or not file.filename:
            return JSONResponse({"error": "No file uploaded."}, status_code=400)

        safe_name = Path(file.filename).name
        unique_name = f"{uuid.uuid4().hex}_{safe_name}"
        file_path = os.path.join(UPLOAD_DIR, unique_name)

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        try:
            result = ingest_document(file_path, original_filename=safe_name)
        finally:
            if os.path.exists(file_path):
                os.remove(file_path)

        return {"status": "success", "filename": safe_name, "result": result}

    except Exception as e:
        traceback_str = traceback.format_exc()
        logger.exception("Document upload failed: %s", e)
        return JSONResponse({"error": str(e), "trace": traceback_str}, status_code=500)
