# Phase 1: RAG by hand

## 1. What we built

RepoPilot can now read a folder of Markdown files, cut them into overlapping chunks, turn each
chunk into a vector with a local embedding model, and store the vectors in a FAISS index saved
to disk. `repopilot ask "..."` finds the chunks closest to the question and asks Gemini to
answer from those chunks only, citing them as `[1]`, `[2]`. Before this phase RepoPilot could
call an LLM but knew nothing about any project; now it answers from a project's own docs.

The corpus is DevPath's 10 Markdown files (`data/devpath-docs/`, MIT licence, commit
`132f334`): 55 chunks.

## 2. Follow one input

`uv run repopilot index data/devpath-docs`, then
`uv run repopilot ask "How does DevPath score and rank projects?"` (real run, `gemini-3.6-flash`).

**Indexing**

1. `cli.py:main` reads `RetrievalSettings`: model `BAAI/bge-small-en-v1.5`, chunks of 200
   words with 40 overlapping, index in `.repopilot/index`. No API key is needed for this.
2. `ingest/loader.py:load_markdown` returns 10 `Document`s in sorted order, for example
   `Document(id="docs/architecture.md", source="docs/architecture.md", text="# Architecture...")`.
3. `ingest/chunking.py:chunk_document` finds every word's position with `\S+`, then slices
   windows of 200 words starting at word 0, 160, 320... Each window is an exact slice of the
   original, so line breaks survive. Result: 55 `Chunk`s such as
   `Chunk(id="docs/architecture.md#2", doc_id=..., position=2, text="...WEIGHT_SKILL = 3...")`.
4. `retrieval/embeddings.py:SentenceTransformerEmbedder.embed_documents` gives a
   `(55, 384)` float32 array. `l2_normalize` makes every row length 1.
5. `retrieval/index.py:VectorIndex.build` adds the rows to `faiss.IndexFlatIP(384)`. Row *i*
   of FAISS is `chunks[i]`.
6. `VectorIndex.save` writes `index.faiss` (84 KB of raw vectors) and `chunks.json` (the
   chunk texts, the model name, and the SHA-256 of `index.faiss`).

**Asking**

1. `VectorIndex.load` checks the hash in `chunks.json` matches `index.faiss`, then that the
   vector count (55) equals the chunk count (55).
2. `rag.py:answer` calls `index.search`: the question becomes one 384-number vector, is
   normalised, and FAISS returns the 5 rows with the highest inner product:

   | score | chunk |
   |---|---|
   | 0.831 | docs/project_overview.md#0 |
   | 0.820 | docs/project_overview.md#1 |
   | 0.765 | docs/project_overview.md#2 |
   | 0.749 | docs/architecture.md#2 |
   | 0.746 | docs/architecture.md#0 |

3. `prompts/answer.py:build_user_message` wraps each chunk as
   `<source id="1" file="docs/project_overview.md">...</source>` and adds the question.
   The system prompt (`answer-v1`) says: only use the sources, cite `[n]`, and reply
   "The docs do not cover this." if they don't.
4. `llm/client.py:GeminiLLM.complete` (Phase 0) sends it: 1845 input, 245 output and 967
   thinking tokens.
5. `rag.py:parse_citations` finds `[2]`, `[1, 2, 4]`, `[4]` in the reply, so `cited=[2, 1, 4]`.
6. The CLI prints the answer ("3 points per matching skill (`WEIGHT_SKILL = 3`) [4]...") and
   maps each cited number back to its chunk ID and score.

## 3. Reading order

1. `ingest/loader.py`: what a `Document` is.
2. `ingest/chunking.py`: the window loop and why it `break`s.
3. `retrieval/embeddings.py`: `l2_normalize` and the `Embedder` protocol.
4. `retrieval/index.py`: the most important file. Look at how `chunks` and the FAISS index are
   kept together, the `-1` filter in `search`, and both checks in `load`.
5. `prompts/answer.py`, then `rag.py`: how retrieved text becomes a prompt.
6. `cli.py`: the wiring. `tests/conftest.py:HashEmbedder` shows how tests avoid the real model.

## 4. Design decisions

| Decision | Alternative | Pros | Cons | Alternative wins when |
|---|---|---|---|---|
| Chunks by **words** (200, overlap 40) | By characters, by tokens, or by Markdown heading | Simple; never cuts a word; size roughly predictable | A chunk can start mid-sentence or mix two sections | Docs have strong structure: split by headings (Phase 9 does code-aware chunking) |
| **`bge-small-en-v1.5`** | `all-MiniLM-L6-v2` | Better retrieval quality; 512-token limit fits a 200-word chunk | Slightly bigger (~130 MB) | You need the fastest possible model |
| **`IndexFlatIP`** (exact search) | IVF or HNSW (approximate) | Always finds the true top k; no training or tuning | Checks every vector: slow past ~1M vectors | The corpus has millions of chunks |
| Metadata in **JSON** next to FAISS | SQLite | Readable, easy to inspect and break on purpose | Whole file loaded into memory | Many thousands of chunks or partial updates (Phase 3) |
| **SHA-256** of the index inside the metadata | Count check only | Catches files from two different builds even with equal counts | Doesn't catch an edit to a chunk's text | Never: it costs one line |
| Retrieval settings **separate** from the API key | One `Settings` class | `repopilot index` works offline with no key | Two classes to know about | Never, for this tool |
| PyTorch from the **CPU-only index** | Default PyPI torch | CI on Linux avoids ~3 GB of CUDA libraries | A small `[tool.uv.sources]` block to understand | You have an NVIDIA GPU and want fast embedding |

## 5. What the framework hides

| Tool | What it does for us | What we would write without it |
|---|---|---|
| sentence-transformers 6.3.0 | Tokenises text, runs the transformer, averages token vectors into one, and (for this model) normalises | Load tokenizer and weights with `transformers`, run batches, pooling |
| FAISS 1.16.1 | Fast inner product of one query against all rows, top-k selection, binary save/load | `scores = vectors @ query; np.argsort(-scores)[:k]`: fine at our size, slow at millions |

FAISS stores **only numbers**. It has no idea what text a row came from, which is why
`chunks.json` exists.

## 6. Must-know edge concepts

1. **Inner product equals cosine only for unit vectors.** `a·b = |a||b|cos θ`. Without
   normalising, a long vector scores high for being long. `bge-small` already outputs unit
   vectors (we checked: norms 0.99999 to 1.0), so for this model skipping `l2_normalize`
   changes nothing. Another model might not normalise, so the step stays.
2. **Search always returns something.** "What is the capital of France?" still gets a top
   match with score 0.427, and "How do I bake sourdough bread?" gets 0.527. On-topic
   questions score 0.75 to 0.83. Similarity is never zero, so you cannot tell "relevant" from
   "nearest of the irrelevant" without a threshold. Phases 4 and 6 measure that.
3. **The two files must stay together.** FAISS answers "row 17". If `chunks.json` came from
   another build, row 17 is a different chunk, and you get a confident answer citing the wrong
   text. Hence the hash and count checks, and the temp-file-then-rename writes.
4. **FAISS pads with `-1`.** Asking for `k=50` from 55 chunks is fine, but from 3 chunks FAISS
   returns 3 real rows and 47 rows of `-1`. In Python, `chunks[-1]` silently gives the *last*
   chunk, so forgetting the filter returns duplicates, not an error.

## 7. How it breaks

- `gemini-3.8-flash` (the default) failed all three attempts on the first `ask`; the same
  question passed on `gemini-3.6-flash` in 38 s.
- Off-topic questions still get 5 chunks, and only the prompt asks the model to decline.
  There is no structured "I don't know" yet (Phase 2).
- Citations are parsed with a regex and not validated: a reply citing `[9]` is shown as
  "matches no retrieved chunk", not rejected (Phase 2).
- Editing a chunk's text in `chunks.json` is not detected; the hash covers the vectors only.
- A source containing `</source>` could close our tag early and inject text (Phase 18).
- Chunks ignore Markdown headings, so a chunk can lose the heading that gives it context.
- Any change to the docs means re-embedding everything (Phase 3 makes indexing incremental).
- API errors from Gemini reach the CLI as a Python traceback, not a one-line message.

## 8. Interview questions

<details><summary>1. Why do we split documents into chunks instead of embedding whole files?</summary>

An embedding compresses text into one vector. A whole file about many topics becomes a blurry
average that matches nothing well, and it may exceed the model's input limit (512 tokens here,
the rest is cut off silently). Small chunks each hold roughly one idea, so the vector is sharp,
and the prompt only carries the relevant parts. Overlap keeps a sentence that crosses a
boundary whole in at least one chunk.
</details>

<details><summary>2. Why normalise vectors before using an inner-product index?</summary>

Inner product is `|a||b|cos θ`. Normalising makes `|a| = |b| = 1`, so the score is pure cosine:
it measures direction (meaning), not length. Without it, longer vectors win regardless of
topic. Our test `test_normalized_search_ranks_by_direction_not_length` shows a chunk repeating
"cats" 20 times would beat an exact match on raw inner product.
</details>

<details><summary>3. FAISS returned row 17. How do you get the text, and what can go wrong?</summary>

`chunks[17]` from the metadata file saved alongside. If the metadata is from a different build
or lost a row, row 17 points at the wrong chunk with no error. We store the index's SHA-256 in
the metadata and compare counts on load, so a mismatched pair fails loudly instead.
</details>

<details><summary>4. When would you replace IndexFlatIP?</summary>

When exact search gets too slow, roughly past a million vectors or under tight latency limits.
Then an approximate index (IVF, HNSW) checks only part of the data, trading a little recall for
much more speed. At 55 chunks exact search takes microseconds, so approximation would only add
tuning and possible misses.
</details>

<details><summary>5. The model answered "3 points per matching skill [4]". How do you know it's true?</summary>

Right now, only by reading chunk 4 yourself: we check that `[4]` is a number we sent, but not
that chunk 4 says that. Here it does (`WEIGHT_SKILL = 3` in `docs/architecture.md#2`). Phase 2
validates citations against the retrieved IDs, and Phase 4 measures faithfulness (whether
claims are supported by the cited text) across a whole question set.
</details>

## Versions and docs

| Library | Version | Docs |
|---|---|---|
| sentence-transformers | 6.3.0 | https://sbert.net, v6 notes: https://github.com/huggingface/sentence-transformers/releases/tag/v6.0.0 |
| faiss-cpu | 1.16.1 | https://github.com/facebookresearch/faiss/wiki |
| torch | 2.16.0+cpu | uv with PyTorch: https://docs.astral.sh/uv/guides/integration/pytorch/ |
| numpy | 2.5.5 | https://numpy.org/doc/stable/ |
| Embedding model | `BAAI/bge-small-en-v1.5` | https://huggingface.co/BAAI/bge-small-en-v1.5 |
