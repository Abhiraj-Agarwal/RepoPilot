from conftest import HashEmbedder
from repopilot.ingest.chunking import Chunk
from repopilot.llm.fake import FakeLLM
from repopilot.prompts import answer as answer_prompt
from repopilot.rag import answer, parse_citations
from repopilot.retrieval.index import VectorIndex

CHUNKS = [
    Chunk(id="a.md#0", doc_id="a.md", source="a.md", position=0, text="Run tests with pytest."),
    Chunk(id="b.md#0", doc_id="b.md", source="b.md", position=0, text="Deploy with docker."),
]


def test_parse_citations_handles_lists_and_repeats() -> None:
    assert parse_citations("A [2]. B [1, 3]. C [2]. Not a cite: [x] or [].") == [2, 1, 3]
    assert parse_citations("No citations here.") == []


def test_answer_sends_numbered_sources_and_returns_citations(embedder: HashEmbedder) -> None:
    index = VectorIndex.build(CHUNKS, embedder)
    llm = FakeLLM(["Use pytest [1]."])
    result = answer("how do I run tests with pytest", index, embedder, llm, k=2)

    ((system, user),) = llm.calls
    assert system.role == "system" and system.content == answer_prompt.SYSTEM
    # The best match is source 1, and every retrieved chunk is in the prompt with its file.
    assert '<source id="1" file="a.md">\nRun tests with pytest.\n</source>' in user.content
    assert '<source id="2" file="b.md">' in user.content
    assert user.content.endswith("Question: how do I run tests with pytest")

    assert result.cited == [1]
    assert result.sources[0].chunk.id == "a.md#0"
    assert result.prompt_version == answer_prompt.VERSION
    assert result.response.text == "Use pytest [1]."


def test_prompt_tells_the_model_how_to_decline() -> None:
    assert answer_prompt.NOT_COVERED in answer_prompt.SYSTEM
