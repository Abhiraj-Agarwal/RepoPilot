import json
from pathlib import Path

import pytest

from conftest import HashEmbedder
from repopilot.cli import main
from repopilot.llm.fake import FakeLLM
from repopilot.retrieval.index import META_FILE


@pytest.fixture
def docs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Run in an empty folder so neither a real .env nor a real index is picked up.
    monkeypatch.chdir(tmp_path)
    for name in ("INDEX_DIR", "CHUNK_SIZE", "CHUNK_OVERLAP", "TOP_K", "EMBEDDING_MODEL"):
        monkeypatch.delenv(name, raising=False)
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "setup.md").write_text("Install with uv sync. Run tests with pytest.", "utf-8")
    (folder / "deploy.md").write_text("Deploy the app with docker compose up.", "utf-8")
    return folder


def test_index_then_ask_prints_a_cited_answer(
    docs: Path, embedder: HashEmbedder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["index", str(docs)], embedder=embedder) == 0
    assert "Indexed 2 documents as 2 chunks" in capsys.readouterr().out

    llm = FakeLLM(["Run tests with pytest [1]. Also see [9]."])
    assert main(["ask", "how do I run tests", "-k", "2"], embedder=embedder, llm=llm) == 0
    out = capsys.readouterr().out
    assert "Run tests with pytest [1]." in out
    assert "[1] setup.md#0" in out
    assert "[9] matches no retrieved chunk" in out
    assert "prompt=answer-v1" in out


def test_ask_without_an_index_explains_what_to_run(
    docs: Path, embedder: HashEmbedder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ask", "anything"], embedder=embedder, llm=FakeLLM()) == 1
    assert "repopilot index" in capsys.readouterr().err


def test_ask_fails_loudly_when_a_metadata_row_is_missing(
    docs: Path, embedder: HashEmbedder, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["index", str(docs)], embedder=embedder)
    meta_path = Path(".repopilot/index") / META_FILE
    meta = json.loads(meta_path.read_text("utf-8"))
    meta["chunks"].pop()
    meta_path.write_text(json.dumps(meta), "utf-8")
    assert main(["ask", "anything"], embedder=embedder, llm=FakeLLM()) == 1
    assert "2 vectors but there are 1 chunks" in capsys.readouterr().err


def test_index_of_a_missing_folder_reports_an_error(
    docs: Path, embedder: HashEmbedder, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["index", "no-such-folder"], embedder=embedder) == 1
    assert "Not a folder" in capsys.readouterr().err
