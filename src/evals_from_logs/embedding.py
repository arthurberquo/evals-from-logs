"""Local sentence embeddings, normalized to length 1."""

import hashlib
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"
CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache"


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    return TextEmbedding(MODEL, cache_dir=str(CACHE_DIR / "models"))


def embed(texts: Sequence[str]) -> np.ndarray:
    vectors = np.array(list(_model().embed(list(texts))), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def embed_cached(texts: Sequence[str]) -> np.ndarray:
    """Embed once per exact list of texts, then reuse the file."""
    digest = hashlib.sha256("\0".join([MODEL, *texts]).encode()).hexdigest()[:16]
    path = CACHE_DIR / f"vectors-{digest}.npy"
    if not path.exists():
        CACHE_DIR.mkdir(exist_ok=True)
        np.save(path, embed(texts))
    return np.load(path)
