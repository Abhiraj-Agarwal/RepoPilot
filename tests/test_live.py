"""Tests that call the real model. Run with: uv run pytest -m live -s

Cost: two requests, together well under one US cent. The RAG test also downloads the
embedding model (about 130 MB) the first time.
"""

from pathlib import Path

import pytest

from repopilot.config import get_settings
from repopilot.ingest.chunking import chunk_documents
from repopilot.ingest.loader import load_markdown
from repopilot.llm.client import GeminiLLM, Message
from repopilot.rag import answer
from repopilot.retrieval.embeddings import SentenceTransformerEmbedder
from repopilot.retrieval.index import VectorIndex

CORPUS = Path(__file__).parent.parent / "data" / "corpus"


@pytest.mark.live
def test_real_reply_with_token_counts() -> None:
    # No skip when the key is missing: a silently skipped live test looks like a pass.
    settings = get_settings()
    result = GeminiLLM(settings).complete(
        [
            Message(role="system", content="Answer in one short sentence."),
            Message(role="user", content="What is a GitHub issue?"),
        ]
    )
    print(
        f"\nmodel={result.model} input_tokens={result.input_tokens} "
        f"output_tokens={result.output_tokens} thinking_tokens={result.thinking_tokens}"
        f"\ntext={result.text!r}"
    )
    # Assert on shape, never wording: model output varies from run to run.
    assert result.text.strip()
    assert result.input_tokens > 0
    assert result.output_tokens > 0
    # Catches a retired model ID being silently routed to a different model.
    assert result.model.startswith(settings.llm_model)


@pytest.mark.live
def test_real_rag_answer_cites_retrieved_chunks(tmp_path: Path) -> None:
    settings = get_settings()
    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    chunks = chunk_documents(load_markdown(CORPUS), settings.chunk_size, settings.chunk_overlap)
    VectorIndex.build(chunks, embedder).save(tmp_path)
    index = VectorIndex.load(tmp_path)

    question = "Why does RepoPilot not send a temperature setting to Gemini?"
    result = answer(question, index, embedder, GeminiLLM(settings), k=5)
    print(f"\n{result.response.text}\ncited={result.cited} model={result.response.model}")
    # The Phase 0 walkthrough explains this, so the reply must cite, and only sources it was given.
    assert result.cited
    assert all(1 <= n <= len(result.sources) for n in result.cited)
