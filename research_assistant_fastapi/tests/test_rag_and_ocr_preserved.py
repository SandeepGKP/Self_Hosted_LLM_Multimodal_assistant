"""Tests for chunking, OCR preservation, hybrid vector search, and code block formatting."""

import inspect
from rag import document_util
from rag.pipeline import fix_code_blocks
from rag.vector_store import HybridVectorStore


def _deterministic_embed(text: str):
    """Simple deterministic 16-d embedding for offline unit tests."""
    vec = [0.0] * 16
    for idx, ch in enumerate(text.lower().encode("utf-8")):
        vec[idx % 16] += (ch % 31) / 31.0
    return vec


def test_ocr_function_preserved_untouched():
    src = inspect.getsource(document_util.extract_text_from_image)
    assert "https://ocr-microservice-02ej.onrender.com/api/ocr" in src


def test_chunk_document_pages_preserves_metadata():
    pages = [
        (1, "First page discusses Kenya mobile money Tier 2 KYC limits up to KES 150,000 daily."),
        (2, "Second page covers Longhorn distributed storage and Ollama GGUF Q4_K_M inference."),
    ]
    chunks = document_util.chunk_document_pages(pages, filename="policy.pdf", chunk_size=200, overlap=20)
    assert len(chunks) == 2
    assert chunks[0]["metadata"]["filename"] == "policy.pdf"
    assert chunks[0]["metadata"]["page_number"] == 1
    assert chunks[1]["metadata"]["page_number"] == 2


def test_hybrid_search_and_no_negative_index_duplication():
    store = HybridVectorStore()
    docs = [
        "Ollama runs GGUF Q4_K_M models on NVIDIA GPU nodes.",
        "Hermes agent connects via OpenAI-compatible API on CPU worker nodes.",
    ]
    embeddings = [_deterministic_embed(d) for d in docs]
    store.add_documents(docs, metadatas=[{"filename": "a.pdf"}, {"filename": "b.pdf"}], embeddings=embeddings)

    # Request top_k larger than corpus size to verify -1 FAISS index bug is fixed
    hits = store.hybrid_search("Ollama GGUF GPU", query_embedding=_deterministic_embed("Ollama GGUF GPU"), top_k=5)
    assert len(hits) == 2
    assert hits[0].text == docs[0]


def test_fix_code_blocks_keeps_closing_fences():
    md = "Here is a command:\n```bash\nkubectl get pods -A\n```"
    fixed = fix_code_blocks(md)
    assert fixed.count("```") == 2
