"""Split documents into overlapping, word-based chunks."""

import re

from pydantic import BaseModel, ConfigDict

from repopilot.ingest.loader import Document


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str  # "<document id>#<position>", e.g. "docs/architecture.md#3"
    doc_id: str
    source: str
    position: int  # 0 for the first chunk of its document
    text: str


def chunk_document(document: Document, size: int, overlap: int) -> list[Chunk]:
    """Cut `document` into windows of `size` words, each sharing `overlap` words with the next.

    Overlap means a sentence cut at one chunk's end is still whole at the next one's start.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError(f"Need size > 0 and 0 <= overlap < size, got {size=} {overlap=}.")
    # Word positions in the original text, so each chunk is an exact slice of it and keeps the
    # Markdown line breaks that a split-and-join would lose.
    words = list(re.finditer(r"\S+", document.text))
    chunks = []
    for position, first in enumerate(range(0, len(words), size - overlap)):
        window = words[first : first + size]
        text = document.text[window[0].start() : window[-1].end()]
        chunks.append(
            Chunk(
                id=f"{document.id}#{position}",
                doc_id=document.id,
                source=document.source,
                position=position,
                text=text,
            )
        )
        if first + size >= len(words):
            break  # this window reached the end; another would only repeat the overlap
    return chunks


def chunk_documents(documents: list[Document], size: int, overlap: int) -> list[Chunk]:
    return [chunk for doc in documents for chunk in chunk_document(doc, size, overlap)]
