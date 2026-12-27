"""Read a folder of Markdown files into Documents."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict


class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    # Stable key used to build chunk IDs. For files it is the same as `source`; later, GitHub
    # issues will have an ID (the issue number) that differs from their source (a URL).
    id: str
    text: str
    # Where a reader can find the original, shown next to citations.
    source: str


def load_markdown(folder: Path) -> list[Document]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Not a folder: {folder}")
    documents = []
    # Sorted so the same folder always gives the same order, and so the same chunk IDs.
    for path in sorted(folder.rglob("*.md")):
        # Relative and with forward slashes, so an index built on Windows works on Linux.
        name = path.relative_to(folder).as_posix()
        documents.append(Document(id=name, text=path.read_text(encoding="utf-8"), source=name))
    return documents
