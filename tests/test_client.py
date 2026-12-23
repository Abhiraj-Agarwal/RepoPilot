from typing import Any

import httpx2
import pytest
from google.genai import errors, types

from repopilot.config import Settings
from repopilot.llm.client import GeminiLLM, Message, http_options, is_transient

USER = [Message(role="user", content="Say hi")]


def gemini_response(text: str | None = "hi", model: str = "gemini-3.8-flash"):
    parts = [types.Part(text=text)] if text is not None else []
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=parts),
                finish_reason=types.FinishReason.STOP if text else types.FinishReason.SAFETY,
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=5, candidates_token_count=2, thoughts_token_count=7
        ),
        model_version=model,
    )


def api_error(code: int) -> errors.APIError:
    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "message": "simulated"}})


class StubClient:
    """Stands in for genai.Client: plays back scripted outcomes and records each call."""

    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []
        self.models = self

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def make_llm(*outcomes: Any, attempts: int = 3) -> tuple[GeminiLLM, StubClient, list[float]]:
    settings = Settings(gemini_api_key="k", llm_max_attempts=attempts, _env_file=None)
    stub, sleeps = StubClient(*outcomes), []
    return GeminiLLM(settings, client=stub, sleep=sleeps.append), stub, sleeps


def test_returns_text_and_token_counts() -> None:
    llm, stub, _ = make_llm(gemini_response("hi"))
    result = llm.complete(USER)
    assert (result.text, result.model) == ("hi", "gemini-3.8-flash")
    assert (result.input_tokens, result.output_tokens, result.thinking_tokens) == (5, 2, 7)
    assert stub.calls[0]["model"] == "gemini-3.8-flash"


def test_maps_system_and_assistant_roles() -> None:
    llm, stub, _ = make_llm(gemini_response())
    llm.complete(
        [
            Message(role="system", content="Be brief."),
            Message(role="user", content="Q1"),
            Message(role="assistant", content="A1"),
            Message(role="user", content="Q2"),
        ]
    )
    call = stub.calls[0]
    assert call["config"].system_instruction == "Be brief."
    assert [c.role for c in call["contents"]] == ["user", "model", "user"]


@pytest.mark.parametrize(
    "error", [api_error(429), api_error(503), httpx2.ReadTimeout("slow"), httpx2.ConnectError("x")]
)
def test_transient_error_is_retried(error: Exception) -> None:
    llm, stub, sleeps = make_llm(error, gemini_response("ok"))
    assert llm.complete(USER).text == "ok"
    assert len(stub.calls) == 2
    assert len(sleeps) == 1


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_permanent_error_is_not_retried(code: int) -> None:
    llm, stub, sleeps = make_llm(api_error(code))
    with pytest.raises(errors.APIError) as info:
        llm.complete(USER)
    assert info.value.code == code
    assert len(stub.calls) == 1
    assert sleeps == []


def test_gives_up_after_max_attempts() -> None:
    llm, stub, sleeps = make_llm(api_error(503), api_error(503), api_error(503), attempts=3)
    with pytest.raises(errors.ServerError):
        llm.complete(USER)
    assert len(stub.calls) == 3
    assert len(sleeps) == 2


def test_empty_response_raises_with_finish_reason() -> None:
    llm, _, _ = make_llm(gemini_response(text=None))
    with pytest.raises(RuntimeError, match="SAFETY"):
        llm.complete(USER)


def test_rerouted_model_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    llm, _, _ = make_llm(gemini_response(model="gemini-3.5-flash-lite"))
    assert llm.complete(USER).model == "gemini-3.5-flash-lite"
    assert "provider ran gemini-3.5-flash-lite" in caplog.text


def test_system_only_messages_are_rejected() -> None:
    llm, stub, _ = make_llm()
    with pytest.raises(ValueError):
        llm.complete([Message(role="system", content="x")])
    assert stub.calls == []


def test_http_options_use_milliseconds_and_no_sdk_retries() -> None:
    options = http_options(Settings(gemini_api_key="k", llm_timeout_seconds=2.5, _env_file=None))
    assert options.timeout == 2500
    assert options.retry_options is None


def test_unrelated_errors_are_not_transient() -> None:
    assert not is_transient(ValueError("bug in our code"))
