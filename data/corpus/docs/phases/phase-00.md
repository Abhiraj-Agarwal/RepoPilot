# Phase 0 walkthrough: project skeleton

## 1. What we built

We set up a Python 3.12 project managed by `uv`, with `ruff`, `pytest` and a GitHub Actions CI. We added one settings module that fails clearly when the API key is missing, and one LLM client that every future model call must go through. The client has a timeout and retries only errors where a second try can help. A `FakeLLM` with the same interface lets tests run with no network and no key.

**New capability:** RepoPilot can now send a chat to Gemini and get back the text plus input, output and thinking token counts. Before this phase there was no project at all, only loose experiment scripts, now kept in `experiments/`.

## 2. Follow one input

This is the real live-test run from 2026-12-23. It shows a success on `gemini-3.6-flash` and the failure on `gemini-3.8-flash` that came before it.

**Step 1: [tests/test_live.py](../../tests/test_live.py) `test_real_reply_with_token_counts` calls `get_settings()`.**
[src/repopilot/config.py](../../src/repopilot/config.py) `get_settings` builds `Settings()`. `pydantic-settings` reads `.env` and the environment. The environment wins, which is how `LLM_MODEL=gemini-3.6-flash` overrode `.env` for this one run.

```text
Settings(gemini_api_key=SecretStr('**********'), llm_model='gemini-3.6-flash',
         llm_timeout_seconds=60.0, llm_max_attempts=3)
```

If the key were missing or blank, this step would raise instead: `ConfigError: GEMINI_API_KEY is not set. Copy .env.example to .env and fill it in, ...`

**Step 2: `GeminiLLM(settings)` in [src/repopilot/llm/client.py](../../src/repopilot/llm/client.py).**
`http_options(settings)` converts seconds to milliseconds, because the SDK's `timeout` is in milliseconds:

```text
HttpOptions(timeout=60000, retry_options=None)   # None = the SDK itself never retries
```

The SDK also sends this deadline to Google as the header `X-Server-Timeout: 60`.

**Step 3: `complete(messages)` calls `to_gemini(messages)`.**

```text
in : [Message(role='system', content='Answer in one short sentence.'),
      Message(role='user',   content='What is a GitHub issue?')]
out: system   = 'Answer in one short sentence.'
     contents = [Content(role='user', parts=[Part(text='What is a GitHub issue?')])]
```

Gemini keeps system instructions separate from the chat and calls the assistant role `model`. That translation happens here and nowhere else.

**Step 4: the retry loop calls `self._client.models.generate_content(...)`.**
On `gemini-3.6-flash`, attempt 1 succeeded and the loop ended with `break`.

On `gemini-3.8-flash` the same code produced this real log:

```text
WARNING LLM attempt 1 failed (504 DEADLINE_EXCEEDED ...); retrying in 0.6s   # Google hit our 60 s deadline
WARNING LLM attempt 2 failed (503 UNAVAILABLE "high demand" ...); retrying in 1.5s
ServerError: 503 UNAVAILABLE                                                  # attempt 3: out of tries, raised
```

`is_transient` returned `True` for 504 and 503, so the loop slept for `backoff_seconds(attempt)` and tried again. On the third failure, `attempt == self._max_attempts`, so the loop re-raised the error.

**Step 5: `to_llm_response(response, 'gemini-3.6-flash')`.**

```text
response.text                            -> 'A GitHub issue is a tracking tool used to manage bugs, ...'
usage_metadata.prompt_token_count        -> 14
usage_metadata.candidates_token_count    -> 22
usage_metadata.thoughts_token_count      -> 302
response.model_version                   -> 'gemini-3.6-flash'   (starts with the requested ID, so no warning)
```

The result is `LLMResponse(text=..., model='gemini-3.6-flash', input_tokens=14, output_tokens=22, thinking_tokens=302)`. The test checks its shape, never its wording.

## 3. Reading order

1. [pyproject.toml](../../pyproject.toml): the dependencies and why `google-genai` is pinned exactly, the ruff rules, and `addopts = "-m 'not live'"`, the line that keeps paid tests out of normal runs.
2. [src/repopilot/config.py](../../src/repopilot/config.py): the `Settings` fields, `SecretStr`, the `_not_blank` validator, and how `get_settings` turns a Pydantic error into one sentence.
3. [src/repopilot/llm/client.py](../../src/repopilot/llm/client.py), top to bottom:
   - `Message` and `LLMResponse` (the data shapes)
   - `LLM` (the interface)
   - `TRANSIENT_STATUS_CODES` and `is_transient` (which errors are retried)
   - `backoff_seconds` and `http_options`
   - `to_gemini` and `to_llm_response` (translation in and out)
   - `GeminiLLM.complete` (the loop)
4. [src/repopilot/llm/fake.py](../../src/repopilot/llm/fake.py): how small a test double can be, and why it fails loudly when its replies run out.
5. [tests/test_client.py](../../tests/test_client.py): `StubClient` replaces the SDK, and `sleep=sleeps.append` means retry tests never actually wait.
6. [tests/test_live.py](../../tests/test_live.py) and [.github/workflows/ci.yml](../../.github/workflows/ci.yml): what runs where, and what never runs in CI.

## 4. Design decisions

**A small `LLM` protocol with two implementations, `GeminiLLM` and `FakeLLM`**
- **Alternative:** one plain function, with tests monkeypatching the SDK.
- **Pros:** callers depend on one method, `complete`, not on the Gemini SDK. Tests pass a `FakeLLM`, and switching provider means editing one file.
- **Cons:** one extra concept (a `Protocol`) to understand.
- **When the alternative wins:** a throwaway script with one call site and no tests.

**A hand-written retry loop, with the SDK's own retries left off**
- **Alternatives:** the SDK's `HttpRetryOptions` (built on `tenacity`), or `tenacity` directly.
- **Pros:** every retry decision sits in about 20 lines you can read and test. Because the SDK never retries when `retry_options=None`, we can't end up with two retry layers multiplying each other.
- **Cons:** we maintain it ourselves, and it ignores the server's `Retry-After` hint.
- **When the alternative wins:** larger systems that need `Retry-After`, retry budgets or circuit breakers. Then use a library and delete ours.

**`get_settings()` reads settings only when called, instead of a module-level `settings = Settings()`**
- **Pros:** importing RepoPilot never needs a key, so unit tests and CI run without one.
- **Cons:** callers must pass settings around. A misconfiguration shows up at first use, not at import time.
- **When the alternative wins:** a long-running server that should refuse to start without its config. Phase 7 checks settings at startup for exactly this reason.

**No `temperature` is sent**
- **Alternative:** `temperature=0`, as the working rules say.
- **Why:** the rule says "if the model supports it". The current [text-generation docs](https://ai.google.dev/gemini-api/docs/text-generation) say Gemini 3.8 Flash and later models deprecate `temperature` and silently ignore it. Sending it would only suggest a control that doesn't exist.
- **Consequence:** outputs vary from run to run, so the noise-floor and repeat-run checks in Phase 4 matter even more.

**An exact model ID, with a warning when the provider runs a different model**
- **Alternative:** an alias such as a "latest" name.
- **Why:** `gemini-2.5-flash` was retired on 2026-12-01 and now silently routes to `gemini-3.5-flash-lite` ([deprecations](https://ai.google.dev/gemini-api/docs/deprecations)). Without the `model_version` check, eval reports would name the wrong model.

**Live tests deselected by default through `addopts`**
- **Alternatives:** a separate test folder, or an environment-variable flag.
- **Pros:** a plain `uv run pytest` can never spend money, and `-m live` opts in. A missing key makes the live test fail rather than skip, because a silent skip looks like a pass.

**`FakeLLM` in `src/`, not `tests/`**
- **Why:** the API tests in Phase 7 and the graph tests in Phase 8 import it as part of the package.
- **Cons:** test-only code ships inside the package.

**GitHub Actions pinned to exact versions (`setup-uv@v10.4.2`)**
- **Why:** `setup-uv` publishes no floating `v10` tag, and our first CI run failed on exactly that. Pinning also stops an action from changing under us. Pinning to a commit SHA would be safer still.

## 5. What the framework hides

| Tool | What it does for us | What we'd write without it |
|---|---|---|
| `pydantic-settings` | Reads `.env` and the environment, converts `"60"` to `60.0`, validates ranges (`gt=0`), and hides secrets behind `SecretStr` | `os.environ.get` plus manual `float()` conversion, our own `.env` parser, and hand-written checks with error messages |
| `google-genai` | Builds the HTTPS request to the `generateContent` endpoint, sets the `x-goog-api-key` header and `X-Server-Timeout`, turns JSON into typed objects, and maps HTTP status codes to `ClientError` (4xx) and `ServerError` (5xx) | An `httpx` POST with a JSON body, parsing `usageMetadata` and `candidates[0].content.parts`, and a status-code switch to raise errors |
| `uv` | Creates `.venv`, resolves 36 packages to exact versions in `uv.lock`, and makes `uv run` use that venv without activating it | `python -m venv`, `pip install`, `pip freeze`, and remembering to activate the venv |

## 6. Must-know edge concepts

1. **Retrying a timeout can cost twice.** A timeout means we stopped waiting, not that Google stopped working. The first attempt may have finished and been billed. LLM calls are not idempotent: repeating one can repeat its cost, and later also its side effects. That's why the attempt count is small.
2. **Retry layers multiply.** If the SDK retried 5 times inside each of our 3 attempts, one call could become 15 requests. That's why `retry_options` stays `None` and our loop is the only layer. Phase 14's job worker must not add a third layer blindly.
3. **Thinking tokens dominate cost.** In the real run, 302 thinking tokens produced a 22-token answer. They're billed as output, and the default thinking level is `medium`.
4. **A model ID can quietly mean a different model.** Retired IDs get rerouted. The only defence is to read `model_version` from every response, which `to_llm_response` does.

## 7. How it breaks

- **The timeout applies to each attempt, not the whole call.** Worst case is about 3 × 60 s plus backoff. The real failed run took 121 s.
- **The pinned model was overloaded.** On 2026-12-23, `gemini-3.8-flash` returned 504 and then 503 twice in each of two runs. The live test passed only on `gemini-3.6-flash`, run once with `LLM_MODEL` overridden. The default stayed `gemini-3.8-flash` until 2026-12-31, when it became `gemini-3.6-flash`.
- **No spend limit is enforced.** The owner deferred the limit, and nothing in code tracks or caps cost yet; that arrives in Phase 16.
- **Truncated answers pass silently.** If generation stops at a token limit (`MAX_TOKENS`), `response.text` holds the partial text and we return it without a warning. Only a fully empty response raises an error.
- **`Retry-After` is ignored.** A 429 may tell us how long to wait. We use our own backoff instead, which could be too short.
- **`FakeLLM` counts words, not tokens.** Tests must not compare its numbers with real token counts.

## 8. Interview questions

1. Why does every LLM call go through one interface?
2. Which errors are safe to retry, and why is a 400 never retried?
3. What is jitter in backoff, and what goes wrong without it?
4. Why doesn't `temperature=0` give identical outputs, and why does this client not send it at all?
5. How do the unit tests run with no API key, and what stops a test from secretly calling the real API?

<details>
<summary>Answers</summary>

1. One interface means one place for timeouts, retries, token accounting and model-version checks, so they can't be forgotten at some call site. It also lets tests use `FakeLLM`, and a provider change touches one file. Later it gives one place to add caching (Phase 16) and tracing (Phase 15).
2. Retry when the same request could succeed later: 429 (rate limit), 408/500/502/503/504/529 (server-side or overload), and timeouts or dropped connections. A 400 means the request itself is wrong (bad input or a bad key). Sending it again fails the same way, wastes time, and with a rate limit can make things worse.
3. Jitter randomises each wait, here `uniform(0, base * 2^(n-1))`. Without it, many clients that failed together during an outage retry at the same instants and overload the recovering server again (a "thundering herd").
4. Even at temperature 0, server-side batching and floating-point differences can change the output, so it reduces variation but doesn't remove it. Gemini 3.8 Flash deprecates `temperature` and silently ignores it, so sending it would suggest a control that doesn't exist. Tests therefore assert on shape, never on wording.
5. `get_settings()` runs only when called, and importing the package needs no key. Unit tests inject `StubClient` or `FakeLLM`. Live tests are deselected by `addopts = "-m 'not live'"`. CI has no key at all, so any test that reached the real API by accident would fail loudly instead of spending money.

</details>

## Versions and docs used

| Tool | Version | Docs |
|---|---|---|
| google-genai | 3.12.0 | https://googleapis.github.io/python-genai/ |
| Gemini API | `gemini-3.8-flash` (pinned at the time; the default became `gemini-3.6-flash` on 2026-12-31 after 3.8 kept failing); live test passed on `gemini-3.6-flash` | https://ai.google.dev/gemini-api/docs/models, `/deprecations`, `/text-generation`, `/thinking` |
| pydantic-settings | 2.16.4 | https://docs.pydantic.dev/latest/concepts/pydantic_settings/ |
| uv | 0.13.7 | https://docs.astral.sh/uv/ |
| ruff | 0.17.8 | https://docs.astral.sh/ruff/ |
| pytest | 9.2.0 | https://docs.pytest.org/ |
| astral-sh/setup-uv | v10.4.2 | https://github.com/astral-sh/setup-uv |
| actions/checkout | v7 | https://github.com/actions/checkout |

The plan's version notes cover LangChain, LangGraph, Langfuse, RAGAS and n8n, none of which Phase 0 uses. The Gemini docs changed the plan in two ways: the model (2.5 Flash is retired) and temperature (ignored by 3.8 Flash).
