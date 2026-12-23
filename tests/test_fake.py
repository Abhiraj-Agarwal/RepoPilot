import pytest

from repopilot.llm.client import LLM, LLMResponse, Message
from repopilot.llm.fake import FakeLLM


def ask(llm: LLM, question: str) -> LLMResponse:
    # Typed against the protocol: shows FakeLLM can stand in wherever an LLM is expected.
    return llm.complete([Message(role="user", content=question)])


def test_replies_come_back_in_order() -> None:
    fake = FakeLLM(["first answer", "second"])
    assert ask(fake, "one").text == "first answer"
    assert ask(fake, "two").text == "second"


def test_records_messages_and_counts_words() -> None:
    fake = FakeLLM(["a b c"])
    result = ask(fake, "how are you")
    assert fake.calls == [[Message(role="user", content="how are you")]]
    assert (result.input_tokens, result.output_tokens, result.thinking_tokens) == (3, 3, 0)
    assert result.model == "fake-llm"


def test_scripted_exception_is_raised() -> None:
    fake = FakeLLM([TimeoutError("simulated")])
    with pytest.raises(TimeoutError):
        ask(fake, "q")


def test_running_out_of_replies_fails_loudly() -> None:
    fake = FakeLLM(["only one"])
    ask(fake, "q1")
    with pytest.raises(AssertionError, match="ran out"):
        ask(fake, "q2")
