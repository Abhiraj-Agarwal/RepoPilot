"""A FAISS vector index plus the chunk metadata it cannot hold itself."""

import hashlib
import json
import os
from pathlib import Path
from typing import Self

import faiss
import numpy as np
from pydantic import BaseModel, ConfigDict

from repopilot.ingest.chunking import Chunk
from repopilot.retrieval.embeddings import Embedder, l2_normalize

INDEX_FILE = "index.faiss"
META_FILE = "chunks.json"


class IndexMismatchError(RuntimeError):
    """The vectors and the chunk metadata do not belong together."""


class SearchResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float  # cosine similarity, from -1 to 1


class VectorIndex:
    """FAISS stores only vectors and answers with row numbers. Row i of the FAISS index is
    `chunks[i]`, so the two must always be built, saved and loaded together.
    """

    def __init__(self, index: faiss.Index, chunks: list[Chunk], embedding_model: str) -> None:
        if index.ntotal != len(chunks):
            raise IndexMismatchError(
                f"The index has {index.ntotal} vectors but there are {len(chunks)} chunks. "
                "Rebuild it with `repopilot index`."
            )
        self._index = index
        self.chunks = chunks
        self.embedding_model = embedding_model

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> Self:
        if not chunks:
            raise ValueError("No chunks to index.")
        vectors = l2_normalize(embedder.embed_documents([c.text for c in chunks]))
        # Exact search over every vector: fine for thousands of chunks, and no tuning needed.
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(index, chunks, embedder.name)

    def search(self, query: str, embedder: Embedder, k: int) -> list[SearchResult]:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}.")
        if embedder.name != self.embedding_model:
            raise ValueError(
                f"Index was built with {self.embedding_model}, not {embedder.name}; "
                "their vectors are not comparable."
            )
        query_vector = l2_normalize(embedder.embed_query(query).reshape(1, -1))
        scores, rows = self._index.search(query_vector, k)
        # When k is larger than the index, FAISS pads the result with row -1.
        return [
            SearchResult(chunk=self.chunks[row], score=float(score))
            for score, row in zip(scores[0], rows[0], strict=True)
            if row != -1
        ]

    def save(self, folder: Path) -> None:
        index_bytes = faiss.serialize_index(self._index).tobytes()
        meta = {
            "embedding_model": self.embedding_model,
            # Ties this metadata to these exact vectors; load() checks it.
            "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
            "chunks": [c.model_dump() for c in self.chunks],
        }
        folder.mkdir(parents=True, exist_ok=True)
        _write_atomic(folder / INDEX_FILE, index_bytes)
        _write_atomic(folder / META_FILE, json.dumps(meta, indent=1).encode("utf-8"))

    @classmethod
    def load(cls, folder: Path) -> Self:
        if not (folder / INDEX_FILE).exists() or not (folder / META_FILE).exists():
            raise FileNotFoundError(f"No index in {folder}. Run `repopilot index <folder>`.")
        index_bytes = (folder / INDEX_FILE).read_bytes()
        meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
        if hashlib.sha256(index_bytes).hexdigest() != meta["index_sha256"]:
            # Same count is not enough: two different builds can have the same size.
            raise IndexMismatchError(
                f"{INDEX_FILE} and {META_FILE} come from different builds. "
                "Rebuild with `repopilot index`."
            )
        index = faiss.deserialize_index(np.frombuffer(index_bytes, dtype=np.uint8))
        chunks = [Chunk.model_validate(c) for c in meta["chunks"]]
        return cls(index, chunks, meta["embedding_model"])


def _write_atomic(path: Path, data: bytes) -> None:
    # Write beside the target, then rename over it: a crash leaves the old file or the new
    # one, never half of one. A crash between the two files is caught by the hash check.
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
