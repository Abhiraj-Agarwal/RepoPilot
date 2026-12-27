import json
from pathlib import Path

import numpy as np
import pytest

from conftest import HashEmbedder
from repopilot.ingest.chunking import Chunk
from repopilot.retrieval.embeddings import l2_normalize
from repopilot.retrieval.index import META_FILE, IndexMismatchError, VectorIndex


def make_chunks(*texts: str) -> list[Chunk]:
    return [
        Chunk(id=f"d.md#{i}", doc_id="d.md", source="d.md", position=i, text=t)
        for i, t in enumerate(texts)
    ]


CHUNKS = make_chunks(
    "install python and run pip install",
    "the scoring engine ranks projects by skills",
    "open a pull request on github",
)


def test_l2_normalize_gives_unit_rows_and_keeps_zero_rows() -> None:
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(out, [[0.6, 0.8], [0.0, 0.0]])
    assert out.dtype == np.float32


def test_search_ranks_the_matching_chunk_first(embedder: HashEmbedder) -> None:
    results = VectorIndex.build(CHUNKS, embedder).search(
        "how are projects ranked by skills", embedder, k=3
    )
    assert results[0].chunk.id == "d.md#1"
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)
    assert all(-1.0001 <= r.score <= 1.0001 for r in results)


def test_normalized_search_ranks_by_direction_not_length(embedder: HashEmbedder) -> None:
    # The long chunk repeats "cats" 20 times. Its raw inner product with the query is 20 against
    # the short chunk's 2, but its direction is mostly "cats", while the short one matches exactly.
    chunks = make_chunks("cats " * 20 + "dogs", "cats purr")
    results = VectorIndex.build(chunks, embedder).search("cats purr", embedder, k=2)
    assert results[0].chunk.text == "cats purr"
    assert results[0].score == pytest.approx(1.0, abs=1e-5)


def test_k_larger_than_the_index_returns_only_real_results(embedder: HashEmbedder) -> None:
    results = VectorIndex.build(CHUNKS, embedder).search("github", embedder, k=50)
    assert len(results) == 3
    assert len({r.chunk.id for r in results}) == 3


def test_k_below_one_is_rejected(embedder: HashEmbedder) -> None:
    with pytest.raises(ValueError):
        VectorIndex.build(CHUNKS, embedder).search("github", embedder, k=0)


def test_empty_chunk_list_is_rejected(embedder: HashEmbedder) -> None:
    with pytest.raises(ValueError):
        VectorIndex.build([], embedder)


def test_search_with_a_different_model_is_rejected(embedder: HashEmbedder) -> None:
    index = VectorIndex.build(CHUNKS, embedder)
    with pytest.raises(ValueError, match="not comparable"):
        index.search("github", HashEmbedder(name="other-model"), k=1)


def test_save_and_reload_give_the_same_results(tmp_path: Path, embedder: HashEmbedder) -> None:
    index = VectorIndex.build(CHUNKS, embedder)
    index.save(tmp_path)
    loaded = VectorIndex.load(tmp_path)
    assert loaded.chunks == index.chunks
    assert loaded.embedding_model == "hash-test"
    assert loaded.search("pull request", embedder, k=3) == index.search(
        "pull request", embedder, k=3
    )


def test_load_fails_loudly_when_a_metadata_row_is_missing(
    tmp_path: Path, embedder: HashEmbedder
) -> None:
    VectorIndex.build(CHUNKS, embedder).save(tmp_path)
    meta = json.loads((tmp_path / META_FILE).read_text(encoding="utf-8"))
    meta["chunks"].pop()
    (tmp_path / META_FILE).write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(IndexMismatchError, match="3 vectors but there are 2 chunks"):
        VectorIndex.load(tmp_path)


def test_load_fails_when_files_come_from_different_builds(
    tmp_path: Path, embedder: HashEmbedder
) -> None:
    VectorIndex.build(CHUNKS, embedder).save(tmp_path / "a")
    VectorIndex.build(make_chunks("x", "y", "z"), embedder).save(tmp_path / "b")
    (tmp_path / "a" / META_FILE).write_bytes((tmp_path / "b" / META_FILE).read_bytes())
    with pytest.raises(IndexMismatchError, match="different builds"):
        VectorIndex.load(tmp_path / "a")


def test_load_without_an_index_explains_what_to_run(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="repopilot index"):
        VectorIndex.load(tmp_path)
