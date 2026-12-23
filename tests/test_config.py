import pytest

from repopilot.config import ConfigError, get_settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # Tests must not depend on the developer's shell or their real .env file.
    for name in ("GEMINI_API_KEY", "LLM_MODEL", "LLM_TIMEOUT_SECONDS", "LLM_MAX_ATTEMPTS"):
        monkeypatch.delenv(name, raising=False)


def test_missing_key_gives_clear_message() -> None:
    with pytest.raises(ConfigError, match="GEMINI_API_KEY is not set") as info:
        get_settings(_env_file=None)
    assert ".env.example" in str(info.value)


def test_blank_key_is_treated_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    with pytest.raises(ConfigError, match="GEMINI_API_KEY is not set"):
        get_settings(_env_file=None)


def test_key_from_env_and_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    settings = get_settings(_env_file=None)
    assert settings.gemini_api_key.get_secret_value() == "test-key-123"
    assert settings.llm_model == "gemini-3.8-flash"
    assert settings.llm_max_attempts == 3


def test_key_never_appears_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    assert "test-key-123" not in repr(get_settings(_env_file=None))


def test_invalid_value_names_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "0")
    with pytest.raises(ConfigError, match="LLM_TIMEOUT_SECONDS is invalid"):
        get_settings(_env_file=None)
