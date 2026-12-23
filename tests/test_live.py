"""Tests that call the real model. Run with: uv run pytest -m live -s

Cost: one short request, well under one US cent.
"""

import pytest

from repopilot.config import get_settings
from repopilot.llm.client import GeminiLLM, Message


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
