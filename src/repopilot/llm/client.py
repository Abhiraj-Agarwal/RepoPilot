"""The only module that talks to an LLM provider.

The rest of RepoPilot depends on the small `LLM` protocol, never on the Gemini SDK, so tests
can pass a FakeLLM and a provider change touches one file.
"""

import logging
import random
import time
from collections.abc import Callable, Sequence
from typing import Literal, Protocol

import httpx2
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ConfigDict

from repopilot.config import Settings

logger = logging.getLogger(__name__)

Role = Literal["system", "user", "assistant"]


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Role
    content: str


class LLMResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    # The model the provider says actually ran, which can differ from the one requested.
    model: str
    input_tokens: int
    output_tokens: int
    # Gemini 3.x thinks before answering by default; these tokens are billed as output.
    thinking_tokens: int


class LLM(Protocol):
    def complete(self, messages: Sequence[Message]) -> LLMResponse: ...


# Rate limits, server faults and overload are temporary: the same request can succeed later.
# 4xx errors such as 400 (bad request or bad key) or 403 would fail the same way every time.
TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})


def is_transient(exc: BaseException) -> bool:
    if isinstance(exc, errors.APIError):
        return exc.code in TRANSIENT_STATUS_CODES
    # A timeout or dropped connection says nothing about the request, so trying again is fair.
    return isinstance(exc, httpx2.TimeoutException | httpx2.NetworkError)


def backoff_seconds(attempt: int, base: float = 1.0, cap: float = 20.0) -> float:
    # "Full jitter": random waits stop many clients from retrying in lockstep after an outage.
    return random.uniform(0, min(cap, base * 2 ** (attempt - 1)))


def http_options(settings: Settings) -> types.HttpOptions:
    # retry_options stays unset on purpose: the SDK then never retries, so the loop in
    # GeminiLLM.complete is the only retry layer and attempts cannot multiply.
    return types.HttpOptions(timeout=round(settings.llm_timeout_seconds * 1000))  # milliseconds


def to_gemini(messages: Sequence[Message]) -> tuple[str | None, list[types.Content]]:
    """Split our chat messages into Gemini's system instruction and its contents list."""
    system = "\n\n".join(m.content for m in messages if m.role == "system") or None
    contents = [
        # Gemini calls the assistant role "model".
        types.Content(
            role="model" if m.role == "assistant" else "user", parts=[types.Part(text=m.content)]
        )
        for m in messages
        if m.role != "system"
    ]
    if not contents:
        raise ValueError("At least one user or assistant message is required.")
    return system, contents


def to_llm_response(response: types.GenerateContentResponse, requested_model: str) -> LLMResponse:
    if response.text is None:
        reason = response.candidates[0].finish_reason if response.candidates else "no candidates"
        raise RuntimeError(f"Model returned no text (finish reason: {reason}).")
    usage = response.usage_metadata or types.GenerateContentResponseUsageMetadata()
    model = response.model_version or requested_model
    if not model.startswith(requested_model):
        # Retired model IDs can be silently routed to another model; make that visible.
        logger.warning("Requested %s but the provider ran %s", requested_model, model)
    return LLMResponse(
        text=response.text,
        model=model,
        input_tokens=usage.prompt_token_count or 0,
        output_tokens=usage.candidates_token_count or 0,
        thinking_tokens=usage.thoughts_token_count or 0,
    )


class GeminiLLM:
    def __init__(
        self,
        settings: Settings,
        *,
        client: genai.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        # `client` and `sleep` are injectable so tests can simulate failures without waiting.
        self._model = settings.llm_model
        self._max_attempts = settings.llm_max_attempts
        self._sleep = sleep
        self._client = client or genai.Client(
            api_key=settings.gemini_api_key.get_secret_value(), http_options=http_options(settings)
        )

    def complete(self, messages: Sequence[Message]) -> LLMResponse:
        system, contents = to_gemini(messages)
        # No temperature: Gemini 3.5 and later deprecate it and silently ignore custom values.
        config = types.GenerateContentConfig(system_instruction=system)
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model, contents=contents, config=config
                )
                break
            except Exception as exc:
                if attempt == self._max_attempts or not is_transient(exc):
                    raise
                delay = backoff_seconds(attempt)
                logger.warning("LLM attempt %d failed (%s); retrying in %.1fs", attempt, exc, delay)
                self._sleep(delay)
        return to_llm_response(response, self._model)
