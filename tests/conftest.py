import hashlib
import re
from collections.abc import Sequence

import numpy as np
import pytest


class HashEmbedder:
    """A tiny, deterministic stand-in for a real embedding model.

    Each word adds 1 to one of `dim` slots, so texts sharing words point the same way. That is
    enough to test ranking, saving and loading without PyTorch or a model download.
    """

    def __init__(self, name: str = "hash-test", dim: int = 256) -> None:
        self.name = name
        self.dim = dim

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1
        return vector

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([self._vector(t) for t in texts], dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()
