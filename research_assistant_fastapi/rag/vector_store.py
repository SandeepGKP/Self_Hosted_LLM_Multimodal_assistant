"""Persistent hybrid vector store (ChromaDB + FAISS + BM25 + Cross-Encoder Reranker)."""

import json
import logging
import math
import re
import threading
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import get_settings
from rag.embedding import generate_embedding, generate_embeddings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class RetrievedChunk:
    """Normalized retrieval result returned across dense, sparse, and reranked stages."""

    chunk_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    source: str = "hybrid"


class _SimpleBM25:
    """Lightweight BM25 implementation used when rank_bm25 is unavailable."""

    def __init__(self, corpus_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus_tokens = corpus_tokens
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus_tokens)
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avg_dl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 0.0
        self.df: Counter = Counter()
        self.tfs: List[Counter] = []
        for doc in corpus_tokens:
            tf = Counter(doc)
            self.tfs.append(tf)
            for term in tf:
                self.df[term] += 1

    def get_scores(self, query_tokens: List[str]) -> List[float]:
        if self.n_docs == 0:
            return []
        scores = [0.0] * self.n_docs
        for term in query_tokens:
            df = self.df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for idx, tf_map in enumerate(self.tfs):
                freq = tf_map.get(term, 0)
                if freq == 0:
                    continue
                dl = self.doc_lens[idx]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / (self.avg_dl or 1.0)))
                scores[idx] += idf * (freq * (self.k1 + 1.0)) / denom
        return scores


class HybridVectorStore:
    """Thread-safe persistent store supporting ChromaDB, FAISS, BM25 fusion, and cross-encoder reranking."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._reranker = None
        self._reranker_load_attempted = False
        self._chroma_client = None
        self._chroma_collection = None
        self._faiss_index = None
        self._records: List[Dict[str, Any]] = []
        self._bm25 = None
        self._load_persisted_state()

    @property
    def _faiss_dir(self) -> Path:
        return Path(get_settings().faiss_index_dir)

    @property
    def _faiss_index_path(self) -> Path:
        return self._faiss_dir / "index.faiss"

    @property
    def _records_path(self) -> Path:
        return self._faiss_dir / "records.json"

    def _load_persisted_state(self) -> None:
        """Load persisted records and FAISS index from disk if present."""
        self._faiss_dir.mkdir(parents=True, exist_ok=True)
        if self._records_path.exists():
            try:
                self._records = json.loads(self._records_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to load persisted chunk records: %s", exc)
                self._records = []

        if self._faiss_index_path.exists():
            try:
                import faiss

                self._faiss_index = faiss.read_index(str(self._faiss_index_path))
            except ImportError:
                logger.info("faiss-cpu not installed; FAISS persistence skipped.")
            except Exception as exc:
                logger.warning("Failed to load FAISS index: %s", exc)

        self._rebuild_bm25()

    def _save_persisted_state(self) -> None:
        self._faiss_dir.mkdir(parents=True, exist_ok=True)
        self._records_path.write_text(
            json.dumps(self._records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if self._faiss_index is not None:
            try:
                import faiss

                faiss.write_index(self._faiss_index, str(self._faiss_index_path))
            except ImportError:
                pass

    def _rebuild_bm25(self) -> None:
        corpus_tokens = [_tokenize(rec["text"]) for rec in self._records]
        if not corpus_tokens:
            self._bm25 = None
            return
        try:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(corpus_tokens)
        except ImportError:
            self._bm25 = _SimpleBM25(corpus_tokens)

    def _get_chroma_collection(self):
        if self._chroma_collection is not None:
            return self._chroma_collection

        settings = get_settings()
        if settings.vector_store_backend not in ("chroma", "dual"):
            return None

        try:
            import chromadb

            if settings.chroma_host:
                self._chroma_client = chromadb.HttpClient(
                    host=settings.chroma_host,
                    port=settings.chroma_port,
                )
            else:
                Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
                self._chroma_client = chromadb.PersistentClient(
                    path=settings.chroma_persist_dir
                )
            self._chroma_collection = self._chroma_client.get_or_create_collection(
                name=settings.chroma_collection,
                metadata={"hnsw:space": "cosine"},
            )
            return self._chroma_collection
        except ImportError:
            logger.info("chromadb package not installed; using FAISS/in-memory store.")
            return None
        except Exception as exc:
            logger.warning("ChromaDB unavailable (%s); falling back to local index.", exc)
            return None

    def _get_reranker(self):
        if self._reranker_load_attempted:
            return self._reranker
        self._reranker_load_attempted = True

        settings = get_settings()
        if not settings.reranker_enabled:
            return None

        try:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(settings.reranker_model)
            logger.info("Loaded cross-encoder reranker: %s", settings.reranker_model)
        except Exception as exc:
            logger.info("CrossEncoder reranker unavailable (%s); using RRF scores.", exc)
            self._reranker = None
        return self._reranker

    @staticmethod
    def _normalize_vectors(vectors: List[List[float]]) -> np.ndarray:
        arr = np.array(vectors, dtype="float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def add_documents(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        embeddings: Optional[List[List[float]]] = None,
    ) -> List[str]:
        """Embed (if needed) and persist chunks into ChromaDB, FAISS, and BM25."""
        if not texts:
            return []

        metadatas = metadatas or [{} for _ in texts]
        vectors = embeddings if embeddings is not None else generate_embeddings(texts)
        norm_arr = self._normalize_vectors(vectors)
        ids = [str(uuid.uuid4()) for _ in texts]

        with self._lock:
            settings = get_settings()
            # 1. Update FAISS index
            if settings.vector_store_backend in ("faiss", "dual"):
                try:
                    import faiss

                    dim = norm_arr.shape[1]
                    if self._faiss_index is None or self._faiss_index.d != dim:
                        self._faiss_index = faiss.IndexFlatIP(dim)
                    self._faiss_index.add(norm_arr)
                except ImportError:
                    pass

            # 2. Update ChromaDB collection
            collection = self._get_chroma_collection()
            if collection is not None:
                safe_metas = [
                    {k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in m.items()}
                    or {"source": "upload"}
                    for m in metadatas
                ]
                collection.add(
                    ids=ids,
                    documents=texts,
                    embeddings=norm_arr.tolist(),
                    metadatas=safe_metas,
                )

            # 3. Persist chunk records (with normalized vector fallback for pure-numpy dense search)
            for chunk_id, text, meta, vec in zip(ids, texts, metadatas, norm_arr.tolist()):
                self._records.append(
                    {
                        "id": chunk_id,
                        "text": text,
                        "metadata": meta,
                        "embedding": vec,
                    }
                )

            self._rebuild_bm25()
            self._save_persisted_state()

        return ids

    def _dense_search(self, query_embedding: List[float], top_k: int) -> List[RetrievedChunk]:
        if not self._records:
            return []

        settings = get_settings()
        q_norm = self._normalize_vectors([query_embedding])

        # Prefer ChromaDB when active
        collection = self._get_chroma_collection()
        if collection is not None and settings.vector_store_backend in ("chroma", "dual"):
            try:
                count = collection.count()
                if count > 0:
                    res = collection.query(
                        query_embeddings=q_norm.tolist(),
                        n_results=min(top_k, count),
                    )
                    chunks: List[RetrievedChunk] = []
                    ids = res.get("ids", [[]])[0]
                    docs = res.get("documents", [[]])[0]
                    metas = res.get("metadatas", [[]])[0]
                    dists = res.get("distances", [[]])[0]
                    for cid, doc, meta, dist in zip(ids, docs, metas, dists):
                        similarity = max(0.0, 1.0 - float(dist))
                        chunks.append(
                            RetrievedChunk(
                                chunk_id=cid,
                                text=doc,
                                metadata=meta or {},
                                score=similarity,
                                source="chroma",
                            )
                        )
                    return chunks
            except Exception as exc:
                logger.warning("ChromaDB query failed (%s); falling back to FAISS.", exc)

        # FAISS search (with proper 0 <= idx < len(records) guard)
        if self._faiss_index is not None and self._faiss_index.ntotal > 0:
            k = min(top_k, len(self._records))
            scores, indices = self._faiss_index.search(q_norm, k)
            results: List[RetrievedChunk] = []
            for score, idx in zip(scores[0], indices[0]):
                if 0 <= int(idx) < len(self._records):
                    rec = self._records[int(idx)]
                    results.append(
                        RetrievedChunk(
                            chunk_id=rec["id"],
                            text=rec["text"],
                            metadata=rec.get("metadata", {}),
                            score=float(score),
                            source="faiss",
                        )
                    )
            return results

        # Pure-NumPy cosine similarity fallback if neither faiss nor chromadb installed
        valid_records = [r for r in self._records if r.get("embedding")]
        if not valid_records:
            return []
        mat = np.array([r["embedding"] for r in valid_records], dtype="float32")
        sims = (mat @ q_norm[0]).tolist()
        ranked = sorted(zip(valid_records, sims), key=lambda pair: pair[1], reverse=True)[:top_k]
        return [
            RetrievedChunk(
                chunk_id=rec["id"],
                text=rec["text"],
                metadata=rec.get("metadata", {}),
                score=float(sim),
                source="dense_numpy",
            )
            for rec, sim in ranked
        ]

    def _bm25_search(self, query: str, top_k: int) -> List[RetrievedChunk]:
        if not self._records or self._bm25 is None:
            return []
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results: List[RetrievedChunk] = []
        for idx in ranked_indices:
            if scores[idx] <= 0:
                continue
            rec = self._records[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=rec["id"],
                    text=rec["text"],
                    metadata=rec.get("metadata", {}),
                    score=float(scores[idx]),
                    source="bm25",
                )
            )
        return results

    def hybrid_search(
        self,
        query: str,
        query_embedding: Optional[List[float]] = None,
        top_k: Optional[int] = None,
        rerank: Optional[bool] = None,
    ) -> List[RetrievedChunk]:
        """Run Dense + BM25 Reciprocal Rank Fusion (RRF), followed by optional Cross-Encoder reranking."""
        settings = get_settings()
        final_k = top_k or settings.top_k_final
        use_rerank = settings.reranker_enabled if rerank is None else rerank

        with self._lock:
            if not self._records:
                return []
            q_emb = query_embedding if query_embedding is not None else generate_embedding(query)
            dense_hits = self._dense_search(q_emb, top_k=settings.top_k_dense)
            bm25_hits = self._bm25_search(query, top_k=settings.top_k_bm25)

        # Reciprocal Rank Fusion (k=60)
        rrf_k = 60.0
        fused: Dict[str, Tuple[RetrievedChunk, float]] = {}
        for rank, hit in enumerate(dense_hits):
            score = 1.0 / (rrf_k + rank + 1)
            prev_chunk, prev_score = fused.get(hit.chunk_id, (hit, 0.0))
            fused[hit.chunk_id] = (prev_chunk, prev_score + score)

        for rank, hit in enumerate(bm25_hits):
            score = 1.0 / (rrf_k + rank + 1)
            if hit.chunk_id in fused:
                prev_chunk, prev_score = fused[hit.chunk_id]
                prev_chunk.source = "hybrid(dense+bm25)"
                fused[hit.chunk_id] = (prev_chunk, prev_score + score)
            else:
                fused[hit.chunk_id] = (hit, score)

        candidates: List[RetrievedChunk] = []
        for chunk, rrf_score in sorted(fused.values(), key=lambda x: x[1], reverse=True):
            chunk.score = rrf_score
            candidates.append(chunk)

        if use_rerank and len(candidates) > 1:
            reranker = self._get_reranker()
            if reranker is not None:
                pairs = [[query, c.text] for c in candidates]
                rerank_scores = reranker.predict(pairs)
                for chunk, r_score in zip(candidates, rerank_scores):
                    chunk.score = float(r_score)
                    chunk.source = f"{chunk.source}+rerank"
                candidates.sort(key=lambda c: c.score, reverse=True)

        return candidates[:final_k]

    def stats(self) -> Dict[str, Any]:
        """Return index counts and active backend metadata."""
        settings = get_settings()
        with self._lock:
            collection = self._get_chroma_collection()
            return {
                "total_chunks": len(self._records),
                "backend": settings.vector_store_backend,
                "chroma_count": collection.count() if collection is not None else 0,
                "faiss_count": self._faiss_index.ntotal if self._faiss_index is not None else 0,
                "bm25_ready": self._bm25 is not None,
                "reranker_enabled": settings.reranker_enabled,
                "reranker_model": settings.reranker_model,
            }

    def clear(self) -> None:
        """Reset all stored chunks and indices (primarily for tests)."""
        with self._lock:
            self._records = []
            self._bm25 = None
            self._faiss_index = None
            if self._faiss_index_path.exists():
                self._faiss_index_path.unlink()
            if self._records_path.exists():
                self._records_path.unlink()
            collection = self._get_chroma_collection()
            if collection is not None and self._chroma_client is not None:
                name = get_settings().chroma_collection
                self._chroma_client.delete_collection(name)
                self._chroma_collection = self._chroma_client.get_or_create_collection(
                    name=name,
                    metadata={"hnsw:space": "cosine"},
                )


_store_instance: Optional[HybridVectorStore] = None


def get_vector_store() -> HybridVectorStore:
    """Return singleton HybridVectorStore."""
    global _store_instance
    if _store_instance is None:
        _store_instance = HybridVectorStore()
    return _store_instance


def add_text_to_vector_store(text: str, metadata: Optional[Dict[str, Any]] = None) -> List[str]:
    """Backward-compatible helper to add a single text chunk to the vector store."""
    return get_vector_store().add_documents([text], [metadata or {}])


def search(query_embedding: List[float], top_k: int = 3) -> List[str]:
    """Backward-compatible dense search returning chunk strings."""
    hits = get_vector_store()._dense_search(query_embedding, top_k=top_k)
    return [h.text for h in hits]
