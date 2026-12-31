# RepoPilot

RepoPilot takes a GitHub issue, retrieves related code and past issues, triages it,
reproduces the bug in a Docker sandbox, drafts a fix, and opens a pull request only
after a human approves it.

It is built in 21 phases, one tool or idea at a time. The plan is in
[REPOPILOT_BUILD.md](REPOPILOT_BUILD.md), current status in [PROGRESS.md](PROGRESS.md),
and a walkthrough of each finished phase in [docs/phases/](docs/phases/).

## Setup

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # create .venv and install pinned dependencies
cp .env.example .env         # then put your Gemini API key in .env
```

## Commands

```bash
uv run pytest                # unit tests: no network, no API key
uv run pytest -m live -s     # live tests: calls the real model, costs a little
uv run ruff check .          # lint
uv run ruff format .         # format

uv run repopilot index data/corpus                # build the search index (no API key needed)
uv run repopilot ask "Which errors are retried?"  # cited answer from the docs
```

`experiments/` holds earlier learning scripts. They are not part of RepoPilot and are
excluded from lint and tests.
