# RepoPilot progress

Statuses: `NOT STARTED`, `IN PROGRESS`, `AWAITING REVIEW`, `DONE`.

| # | Phase | Status |
|---|---|---|
| **A** | **Foundation** | |
| 0 | Project skeleton | DONE |
| 1 | RAG by hand | AWAITING REVIEW |
| 2 | Answers that can decline | NOT STARTED |
| 3 | Same RAG in LangChain | NOT STARTED |
| 4 | Evaluation | NOT STARTED |
| 5 | Hybrid retrieval | NOT STARTED |
| 6 | Confidence gating | NOT STARTED |
| 7 | API | NOT STARTED |
| **B** | **The agent** | |
| 8 | First graph | NOT STARTED |
| 9 | Move to GitHub | NOT STARTED |
| 10 | Triage agent | NOT STARTED |
| 11 | Reproduction | NOT STARTED |
| 12 | Fix drafting | NOT STARTED |
| 13 | Durable state | NOT STARTED |
| 14 | Ops layer | NOT STARTED |
| **C** | **Production** | |
| 15 | Observability | NOT STARTED |
| 16 | Caching and cost | NOT STARTED |
| 17 | PRs with approval | NOT STARTED |
| 18 | Injection defence | NOT STARTED |
| 19 | Real deployment | NOT STARTED |
| 20 | Write-up | NOT STARTED |

## Decisions log

| Date | Phase | Decision | Why |
|---|---|---|---|
| 2026-12-23 | 0 | LLM: Google Gemini, model `gemini-3.8-flash` | Owner already uses the Gemini SDK. `gemini-2.5-flash` was shut down on 2026-12-01 and its ID now silently routes to `gemini-3.5-flash-lite`, so pinning it would hide the real model. |
| 2026-12-23 | 0 | Monthly spend limit: deferred | Early phases cost almost nothing. Revisit before Phase 4 evals or when cost first matters. |
| 2026-12-23 | 0 | Embeddings: local `sentence-transformers` (added in Phase 1) | Free, offline indexing; accepts the ~1 GB PyTorch install. |
| 2026-12-23 | 0 | Earlier learning scripts moved to `experiments/`, excluded from lint and tests | Keep them for reference without mixing them into RepoPilot. |
| 2026-12-23 | 0 | Remote: github.com/Abhiraj-Agarwal/RepoPilot, push to `main` approved | CI needs the code on GitHub. |
| 2026-12-23 | 0 | No `temperature` sent to Gemini | gemini-3.8-flash deprecates it and silently ignores custom values (Gemini text-generation docs). |
| 2026-12-23 | 0 | Live test run once with `LLM_MODEL=gemini-3.6-flash`; default stays `gemini-3.8-flash` | 3.8 Flash returned 504/503 "high demand" on two runs. 3.6 Flash passed: 14 input, 22 output, 302 thinking tokens. |
| 2026-12-27 | 1 | Workflow for Part A: no separate plan-approval step; build each phase fully, then give a short, simple summary and the key concepts, and pause before the next phase | Owner wants to finish all phases in about a week. Owner-only steps (checking the Phase 4 gold set, labelling judge answers, picking the Phase 6 threshold) still wait for the owner. |
| 2026-12-27 | 1 | Corpus: DevPath's 10 Markdown files at commit `132f334`, copied to `data/devpath-docs/` with its MIT licence | The plan suggests DevPath's docs; a copy in the repo keeps evals reproducible. |
| 2026-12-27 | 1 | Embedding model `BAAI/bge-small-en-v1.5`; chunks of 200 words with 40 overlap; top 5 | Better retrieval than MiniLM, and its 512-token limit fits a 200-word chunk. |
| 2026-12-27 | 1 | PyTorch installed from the CPU-only wheel index | The default Linux wheel adds about 3 GB of CUDA libraries that CI never uses. |
| 2026-12-27 | 1 | Retrieval settings split from LLM settings (`RetrievalSettings`, `Settings` extends it) | `repopilot index` must work without an API key. |
| 2026-12-27 | 1 | `gemini-3.8-flash` failed again on the first `ask`; Phase 1 verified on `gemini-3.6-flash` | 3.8 Flash has now failed on every attempt; owner to decide whether 3.6 Flash becomes the default. |
| 2026-12-31 | 1 | Corpus replaced: RepoPilot's own docs (build plan, README, Phase 0 walkthrough), frozen in `data/corpus/`. The DevPath copy is removed. Supersedes the 2026-12-27 corpus row. | Owner: RepoPilot is a standalone project and must not depend on other projects. A frozen copy keeps scores comparable; refresh it on purpose before the Phase 4 baseline. |
| 2026-12-31 | 1 | Default model is now `gemini-3.6-flash` | Owner's choice after 3.8 Flash kept failing with 503/504. 3.6 Flash also ignores `temperature`, so we still don't send it. |
| 2026-12-31 | 9+ | Open: the build plan names DevPath as the target repo in Phases 9, 12, 14, 17 and 19. A target the owner controls is needed instead. | Decide before Phase 9. |
