"""A scripted LLM for tests: same `complete` interface as GeminiLLM, no network, no key."""

from collections import deque
from collections.abc import Iterable, Sequence

from repopilot.llm.client import LLMResponse, Message


class FakeLLM:
    def __init__(self, replies: Iterable[str | BaseException] = (), *, model: str = "fake-llm"):
        # Each reply is either returned as text or, if it is an exception, raised.
        self._replies = deque(replies)
        self.model = model
        # Every call's messages, so tests can assert on exactly what the code sent.
        self.calls: list[list[Message]] = []

    def complete(self, messages: Sequence[Message]) -> LLMResponse:
        self.calls.append(list(messages))
        if not self._replies:
            # Failing loudly beats returning a default: an unexpected extra call is a bug.
            raise AssertionError(f"FakeLLM ran out of scripted replies on call {len(self.calls)}.")
        reply = self._replies.popleft()
        if isinstance(reply, BaseException):
            raise reply
        return LLMResponse(
            text=reply,
            model=self.model,
            # Word counts are a stand-in; tests should not rely on real tokenizer numbers.
            input_tokens=sum(len(m.content.split()) for m in messages),
            output_tokens=len(reply.split()),
            thinking_tokens=0,
        )
