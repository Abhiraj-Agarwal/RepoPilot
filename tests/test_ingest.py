from pathlib import Path

import pytest

from repopilot.ingest.chunking import chunk_document
from repopilot.ingest.loader import Document, load_markdown


def doc(text: str) -> Document:
    return Document(id="a.md", text=text, source="a.md")


def words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


def test_load_markdown_reads_md_files_recursively_in_order(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "b.md").write_text("bee", encoding="utf-8")
    (tmp_path / "sub" / "a.md").write_text("ay", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    docs = load_markdown(tmp_path)
    assert [d.id for d in docs] == ["b.md", "sub/a.md"]
    assert docs[1].text == "ay" and docs[1].source == "sub/a.md"


def test_load_markdown_rejects_missing_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_markdown(tmp_path / "nope")


def test_neighbouring_chunks_share_exactly_the_overlap() -> None:
    chunks = chunk_document(doc(words(24)), size=10, overlap=3)
    for left, right in zip(chunks, chunks[1:], strict=False):
        assert left.text.split()[-3:] == right.text.split()[:3]
    assert [c.text.split()[0] for c in chunks] == ["w0", "w7", "w14"]


def test_every_word_is_covered_and_the_last_chunk_ends_the_text() -> None:
    chunks = chunk_document(doc(words(24)), size=10, overlap=3)
    covered = {w for c in chunks for w in c.text.split()}
    assert covered == set(words(24).split())
    assert chunks[-1].text.endswith("w23")


def test_chunks_keep_source_position_and_id() -> None:
    chunks = chunk_document(doc(words(24)), size=10, overlap=3)
    assert [c.position for c in chunks] == [0, 1, 2]
    assert [c.id for c in chunks] == ["a.md#0", "a.md#1", "a.md#2"]
    assert all(c.source == "a.md" and c.doc_id == "a.md" for c in chunks)


def test_chunk_text_is_an_exact_slice_keeping_line_breaks() -> None:
    text = "# Title\n\nFirst line.\nSecond line."
    (chunk,) = chunk_document(doc(text), size=50, overlap=5)
    assert chunk.text == text


def test_short_and_empty_documents() -> None:
    assert len(chunk_document(doc(words(4)), size=10, overlap=3)) == 1
    assert chunk_document(doc("  \n "), size=10, overlap=3) == []


def test_no_extra_chunk_when_text_ends_on_a_window_boundary() -> None:
    # 17 words, size 10, overlap 3: windows start at 0 and 7; the second ends at word 17.
    assert len(chunk_document(doc(words(17)), size=10, overlap=3)) == 2


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_invalid_sizes_are_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_document(doc(words(5)), size=size, overlap=overlap)
