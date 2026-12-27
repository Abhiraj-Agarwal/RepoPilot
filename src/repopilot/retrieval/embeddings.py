"""Turning text into vectors whose angle reflects similarity of meaning."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    # Saved with the index: vectors from two different models cannot be compared.
    name: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...  # shape (n, dim)

    def embed_query(self, text: str) -> np.ndarray: ...  # shape (dim,)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to length 1, so inner product equals cosine similarity.

    Without this, a longer vector scores higher just for being long, not for pointing the
    same way as the query.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    # An all-zero vector has no direction; leave it at zero instead of dividing by zero.
    return vectors / np.where(norms == 0, 1, norms)


class SentenceTransformerEmbedder:
    def __init__(self, name: str) -> None:
        # Imported here, not at the top: it loads PyTorch, which takes seconds, and the unit
        # tests and `repopilot --help` never need it.
        from sentence_transformers import SentenceTransformer

        self.name = name
        self._model = SentenceTransformer(name)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        # encode_document / encode_query add whatever prefix the model was trained with, so
        # models that treat questions and passages differently are used correctly.
        return self._model.encode_document(list(texts), show_progress_bar=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self._model.encode_query(text, show_progress_bar=False)
