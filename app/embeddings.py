"""Local E5 embedding generation (CPU)."""
from __future__ import annotations

import threading
from functools import lru_cache
from typing import Any

from app.config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from app.data_loader import Dataset


def build_embedding_text(ds: Dataset, item: dict[str, Any]) -> str:
    """Contextual text for one assembly-part. Quantities/pages are deliberately
    excluded: exact values must come from the structured tables."""
    return (
        f"Motorcycle: {ds.model_name}. "
        f"Model code: {ds.model_code}. "
        f"Assembly: {ds.assembly_name} (assembly number {ds.section_number}). "
        f"Part number: {item['part_number']}. "
        f"Description: {item['description']}."
    )


@lru_cache(maxsize=1)
def get_model() -> Any:
    """Load the local E5 model once per process (CPU)."""
    # Imported lazily so verification does not need to load torch.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


_MODEL_LOCK = threading.RLock()  # web sessions share one process: load and encode one at a time


def warm_model() -> Any:
    """Load the model now (once per process, thread-safe) so the first question is fast."""
    with _MODEL_LOCK:
        return get_model()


def embed_query(text: str) -> list[float]:
    """Embed a search query with the E5 'query:' prefix, normalized."""
    with _MODEL_LOCK:
        vector = get_model().encode(
            f"query: {text}",
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    if vector.shape != (EMBEDDING_DIMENSIONS,):
        raise ValueError(f"Unexpected query embedding shape {vector.shape}")
    return vector.astype("float32").tolist()


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Embed texts with the E5 'passage:' prefix, normalized, on CPU."""
    model = get_model()
    vectors = model.encode(
        [f"passage: {t}" for t in texts],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise ValueError(f"Unexpected embedding shape {vectors.shape}")
    if vectors.shape[1] != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSIONS} dimensions, got {vectors.shape[1]}"
        )
    return vectors.astype("float32").tolist()
