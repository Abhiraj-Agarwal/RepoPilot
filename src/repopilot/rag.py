"""Retrieval-augmented answering: search the index, then ask the LLM using only what was found."""

import re

from pydantic import BaseModel, ConfigDict

from repopilot.llm.client import LLM, LLMResponse, Message
from repopilot.prompts import answer as answer_prompt
from repopilot.retrieval.embeddings import Embedder
from repopilot.retrieval.index import SearchResult, VectorIndex


class Answer(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: str
    # In prompt order: source number n is sources[n - 1].
    sources: list[SearchResult]
    # Source numbers the reply cites, in order of first use. May include numbers that match no
    # source; Phase 2 turns those into a validation error.
    cited: list[int]
    prompt_version: str
    response: LLMResponse


def parse_citations(text: str) -> list[int]:
    """Find [n] and [n, m] markers, in order of first appearance, without duplicates."""
    numbers: list[int] = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        for number in (int(n) for n in group.split(",")):
            if number not in numbers:
                numbers.append(number)
    return numbers


def answer(question: str, index: VectorIndex, embedder: Embedder, llm: LLM, k: int) -> Answer:
    results = index.search(question, embedder, k)
    response = llm.complete(
        [
            Message(role="system", content=answer_prompt.SYSTEM),
            Message(role="user", content=answer_prompt.build_user_message(question, results)),
        ]
    )
    return Answer(
        question=question,
        sources=results,
        cited=parse_citations(response.text),
        prompt_version=answer_prompt.VERSION,
        response=response,
    )
