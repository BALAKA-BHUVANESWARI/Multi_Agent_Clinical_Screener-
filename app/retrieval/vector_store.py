"""Local RAG: sentence-transformers embeddings + a FAISS index over the synthetic abstracts."""

import os
from functools import lru_cache
from typing import List

import numpy as np

from app.config import get_settings
from app.retrieval.ingestion import load_synthetic_records
from app.schemas.research import StudyRecord
from app.services.observability import span


class RetrievalError(Exception):
    """Embedding or FAISS failure."""


@lru_cache(maxsize=2)
def _load_model(name: str):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # keep the CLI output clean
    from sentence_transformers import SentenceTransformer

    try:
        # Use the cached copy when there is one, so a slow or missing network cannot hold up a run.
        return SentenceTransformer(name, device="cpu", local_files_only=True)
    except OSError:
        return SentenceTransformer(name, device="cpu")  # first run: download the model


def embed(texts: List[str]) -> np.ndarray:
    try:
        model = _load_model(get_settings().embedding_model)
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    except Exception as exc:
        raise RetrievalError(f"Embedding failed: {type(exc).__name__}: {exc}") from exc
    return np.asarray(vectors, dtype="float32")


class SyntheticVectorStore:
    def __init__(self, records: List[StudyRecord]):
        import faiss

        self.records = records  # row i of the index is records[i], so metadata is preserved
        vectors = embed([r.abstract for r in records])
        try:
            # Inner product on normalised vectors equals cosine similarity.
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
        except Exception as exc:
            raise RetrievalError(f"Building the FAISS index failed: {exc}") from exc

    def search(self, query: str, top_k: int) -> List[StudyRecord]:
        query_vector = embed([query])
        try:
            scores, rows = self.index.search(query_vector, min(top_k, len(self.records)))
        except Exception as exc:
            raise RetrievalError(f"FAISS search failed: {exc}") from exc
        return [
            self.records[row].model_copy(update={"similarity": round(float(score), 4)})
            for score, row in zip(scores[0], rows[0])
            if row >= 0
        ]


@lru_cache(maxsize=1)
def get_store() -> SyntheticVectorStore:
    """Build the index once per process (eight abstracts take about a second)."""
    with span("tool_call", "faiss.build_index"):
        return SyntheticVectorStore(load_synthetic_records(get_settings().dataset_path))
