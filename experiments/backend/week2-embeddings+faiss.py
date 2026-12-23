"""
RepoPilot — Week 2 Lab: Embeddings, Chunking, FAISS, and RAG
================================================================

Six experiments, each isolating ONE concept from the Week 2 plan. Run them
in order — each one either sets up something the next one uses, or proves a
claim from the explanations with actual numbers instead of asking you to
trust prose.

    1. embedding_shape_demo         -> what an embedding actually looks like
    2. task_type_ablation           -> proves asymmetric encoding matters
    3. chunking_strategy_compare    -> fixed vs recursive vs structural (AST)
    4. similarity_and_normalization -> cosine vs dot vs L2, and anisotropy
    5. faiss_index_lifecycle        -> build, persist, -1 sentinel, ID drift
    6. end_to_end_rag               -> full pipeline: the actual deliverable

Setup:
    pip install google-genai faiss-cpu numpy python-dotenv
    echo "GEMINI_API_KEY=your_key_here" > .env

Run:
    python week2_lab.py            # runs all six in order
    python week2_lab.py 3          # runs only experiment 3
"""

import os
import sys
import ast
import numpy as np
import faiss
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

EMBED_MODEL = "gemini-embedding-001"   # stable, supports task_type incl. CODE_RETRIEVAL_QUERY
GEN_MODEL = "gemini-3.6-flash"         # current stable Flash model as of Aug 2026 —
                                         # check ai.google.dev/gemini-api/docs/models if this
                                         # 404s later, model names move fast


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def embed(texts: list[str], task_type: str | None) -> np.ndarray:
    """Thin wrapper: list of strings -> (N, dim) float32 array.
    task_type=None reproduces the 'naive' bug of not specifying it."""
    config = types.EmbedContentConfig(task_type=task_type) if task_type else None
    resp = client.models.embed_content(model=EMBED_MODEL, contents=texts, config=config)
    return np.array([e.values for e in resp.embeddings], dtype="float32")


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity between every row of a and every row of b."""
    a_n = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_n = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a_n @ b_n.T


# ---------------------------------------------------------------------------
# Shared corpus — 12 short "documents" standing in for GitHub issues + code.
# This is the 10-15 document corpus from the Week 2 plan. Reused across
# experiments 3, 5, and 6 so you're looking at the same material throughout.
# ---------------------------------------------------------------------------

CORPUS = [
    {"id": "issue-4102", "text": "The application terminates unexpectedly immediately after launch. Stack trace points to an uninitialized config object being read before the loader finishes."},
    {"id": "issue-4310", "text": "Users report the CI pipeline has gotten noticeably slower over the past month. Investigation shows the test suite now runs sequentially instead of in parallel after a recent refactor."},
    {"id": "issue-4455", "text": "Memory usage grows without bound when parsing large files. Root cause: parsed AST nodes are cached but never evicted, so the cache grows forever during a long session."},
    {"id": "issue-4501", "text": "Feature request: support async/await syntax in the plugin API so plugins can perform non-blocking I/O without spawning threads manually."},
    {"id": "issue-4602", "text": "Linter configuration is currently hardcoded. Users want to override rules via a .eslintrc file placed in the project root, similar to how ESLint itself works."},
    {"id": "code-config-loader", "text": "def parse_config(path: str) -> dict:\n    with open(path) as f:\n        return json.load(f)\n\n\ndef validate_config(config: dict) -> bool:\n    required = [\"host\", \"port\", \"timeout\"]\n    return all(key in config for key in required)"},
    {"id": "code-retry-logic", "text": "class RetryPolicy:\n    def __init__(self, max_attempts=3, backoff=1.5):\n        self.max_attempts = max_attempts\n        self.backoff = backoff\n\n    def should_retry(self, attempt: int) -> bool:\n        return attempt < self.max_attempts"},
    {"id": "code-cache-evict", "text": "class LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n        self._store = {}\n\n    def evict_if_needed(self):\n        while len(self._store) > self.capacity:\n            oldest = next(iter(self._store))\n            del self._store[oldest]"},
    {"id": "readme-install", "text": "Installation: clone the repository, run pip install -r requirements.txt inside a virtual environment, then copy .env.example to .env and fill in your API key before running any scripts."},
    {"id": "readme-contributing", "text": "Contributions are welcome. Please open an issue before submitting a large pull request, run the test suite locally with pytest, and follow the existing code style enforced by black and ruff."},
    {"id": "issue-4788", "text": "Duplicate of #4455 — same unbounded memory growth, this time observed while parsing YAML instead of JSON. Likely the same root cause in the shared AST cache."},
    {"id": "faq-versioning", "text": "We follow semantic versioning. Breaking changes only land in major versions, and each release is documented in CHANGELOG.md with migration notes where relevant."},
]


# ---------------------------------------------------------------------------
# Experiment 1 — what an embedding actually looks like
# ---------------------------------------------------------------------------

def embedding_shape_demo():
    header("EXPERIMENT 1 — embedding_shape_demo")
    print("Goal: see the actual shape and values, and confirm output size is")
    print("fixed regardless of input length (the pooling/compression point).\n")

    short_text = "app crashes on startup"
    long_text = CORPUS[9]["text"] + " " + CORPUS[10]["text"]  # two READMEs concatenated

    short_vec = embed([short_text], task_type="RETRIEVAL_DOCUMENT")[0]
    long_vec = embed([long_text], task_type="RETRIEVAL_DOCUMENT")[0]

    print(f"short input : {len(short_text)} chars -> embedding shape {short_vec.shape}")
    print(f"long input  : {len(long_text)} chars -> embedding shape {long_vec.shape}")
    print("Same output size both times — pooling forces this, regardless of input length.\n")

    print(f"first 8 values of short_vec: {np.round(short_vec[:8], 4)}")
    print("These are coordinates, not scores. A single value alone means nothing;")
    print("it only becomes meaningful compared against another vector's coordinates.\n")

    norm = np.linalg.norm(short_vec)
    print(f"L2 norm of short_vec (before any normalization we do ourselves): {norm:.4f}")
    print("Gemini embeddings are NOT guaranteed unit-norm by default — this is exactly")
    print("why we explicitly normalize before using inner product as cosine (see Exp 4).")


# ---------------------------------------------------------------------------
# Experiment 2 — does task_type actually matter? Measure it, don't assume it.
# ---------------------------------------------------------------------------

QA_PAIRS = [
    ("why does the app crash on startup", "issue-4102"),
    ("why is the CI pipeline so slow lately", "issue-4310"),
    ("how do I stop memory from growing when parsing files", "issue-4455"),
    ("can plugins do non-blocking network calls", "issue-4501"),
    ("how do I customize linter rules for my project", "issue-4602"),
    # Harder queries below: little/no literal word overlap with the target
    # doc, or a close distractor competing for the same answer. These are
    # where asymmetric task_type is expected to actually earn its keep.
    ("the program dies the moment I open it", "issue-4102"),
    ("our automated tests take way longer to finish than they used to", "issue-4310"),
    ("RAM keeps climbing forever while it processes big documents", "issue-4455"),
    ("same unbounded memory bug but happening on YAML input this time", "issue-4788"),
    ("I want plugins to make network calls without blocking the main thread", "issue-4501"),
    ("can I define my own style rules instead of the built-in ones", "issue-4602"),
    ("how do I read settings from a json file", "code-config-loader"),
    ("implementation of a backoff-based retry mechanism", "code-retry-logic"),
    ("a cache that removes the oldest entry once it's full", "code-cache-evict"),
]


def task_type_ablation():
    header("EXPERIMENT 2 — task_type_ablation")
    print("Goal: measure whether RETRIEVAL_QUERY/RETRIEVAL_DOCUMENT actually")
    print("changes retrieval quality, instead of taking the docs' word for it.\n")

    queries = [q for q, _ in QA_PAIRS]
    correct_ids = [doc_id for _, doc_id in QA_PAIRS]
    doc_texts = [d["text"] for d in CORPUS]
    doc_ids = [d["id"] for d in CORPUS]

    # Correct: asymmetric encoding, query and document roles specified
    q_correct = embed(queries, task_type="RETRIEVAL_QUERY")
    d_correct = embed(doc_texts, task_type="RETRIEVAL_DOCUMENT")

    # Naive: task_type omitted entirely on both sides (the silent bug)
    q_naive = embed(queries, task_type=None)
    d_naive = embed(doc_texts, task_type=None)

    def evaluate(q_emb, d_emb, label):
        sims = cosine_matrix(q_emb, d_emb)          # (n_queries, n_docs)
        ranks, top1_hits = [], 0
        for i, correct_id in enumerate(correct_ids):
            order = np.argsort(-sims[i])             # doc indices, best first
            # HERE SIMS[I] => the row of cosine scores for query i against all docs
            # and order => the indices of those docs sorted by descending score
            # We want to find the rank of the correct doc for this query

            ranked_ids = [doc_ids[j] for j in order]
            rank = ranked_ids.index(correct_id) + 1  # 1-indexed
            ranks.append(rank)
            if rank == 1:
                top1_hits += 1
                # print(f"[{label}] query {i} correct doc {correct_id} ranked 1st")
        mrr = np.mean([1.0 / r for r in ranks])
        # SO it basically, averages the reciprocal of the rank of the correct answer across all queries.
        # to get a single number that reflects how well the retrieval system is doing overall.
        # MRR = mean reciprocal rank, a standard IR metric: average of 1/rank for each query

        print(f"[{label}] ranks of correct doc per query: {ranks}")
        print(f"[{label}] top-1 accuracy: {top1_hits}/{len(queries)}   MRR: {mrr:.3f}")
        return mrr

    print("--- naive (no task_type) ---")
    mrr_naive = evaluate(q_naive, d_naive, "naive")
    print("\n--- correct (asymmetric task_type) ---")
    mrr_correct = evaluate(q_correct, d_correct, "correct")

    print(f"\nMRR change from specifying task_type correctly: {mrr_naive:.3f} -> {mrr_correct:.3f}")
    print("This is silent failure mode #1 from the roadmap, made visible as a number.")
    print("On a 5-query toy set the gap can be noisy — the point is the METHOD:")
    print("build an eval set, measure, don't assume. Same method scales to 200 queries.")


# ---------------------------------------------------------------------------
# Experiment 3 — chunking strategies, side by side, on the SAME input
# ---------------------------------------------------------------------------

SAMPLE_MODULE = '''\
import json

def parse_config(path: str) -> dict:
    """Load a JSON config file from disk."""
    with open(path) as f:
        return json.load(f)


def validate_config(config: dict) -> bool:
    """Check that required keys are present."""
    required = ["host", "port", "timeout"]
    return all(key in config for key in required)


class ConfigLoader:
    """Loads and validates config, caching the result."""

    def __init__(self, path: str):
        self.path = path
        self._cache = None

    def load(self) -> dict:
        if self._cache is None:
            cfg = parse_config(self.path)
            if not validate_config(cfg):
                raise ValueError("invalid config")
            self._cache = cfg
        return self._cache
'''


def fixed_chunk(text: str, size: int = 200) -> list[str]:
    """Dumbest possible chunker: slice every N characters, no regard for content."""
    return [text[i:i + size] for i in range(0, len(text), size)]


def recursive_chunk(text: str, size: int = 200, separators=None) -> list[str]:
    """Try paragraph breaks first, then lines, then sentences, then give up
    and hard-cut. Respects structure where it can, degrades where it can't."""
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]
    if len(text) <= size:
        return [text] if text.strip() else []
    sep, remaining = separators[0], separators[1:]
    if sep == "":
        return fixed_chunk(text, size)
    chunks, current = [], ""
    for piece in text.split(sep):
        candidate = current + sep + piece if current else piece
        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                # if the current chunk is full, push it and start a new one

            if len(piece) > size:
                chunks.extend(recursive_chunk(piece, size, remaining))
                # if the piece itself is too big, recurse on it with the next separator
                # this is the "give up and hard-cut" case eventually
                current = ""
            else:
                current = piece
                # otherwise, start a new current chunk with this piece
    if current:
        chunks.append(current)
        # if there's any leftover current chunk after the loop, add it to the list
    return chunks


def structural_chunk_ast(source: str) -> list[dict]:
    """Split on actual function/class boundaries via the AST. No size target —
    a semantic unit is a semantic unit, however long."""
    tree = ast.parse(source)
    lines = source.splitlines()
    # ast.parse gives us a tree of the code, and we can use the line numbers to extract the text of each function/class definition
    # and lines is a list of the source code lines, so we can slice it based on the line numbers of each node in the AST
    out = []
    for node in tree.body:
        # TREE.BODY MEANS TOP-LEVEL STATEMENTS IN THE MODULE. WE ONLY CARE ABOUT FUNCTION AND CLASS DEFINITIONS AT THE TOP LEVEL.

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # isinstance checks if the node is a function or class definition, including async functions
            # and if it is then we can extract the text of that function/class from the source code using the line numbers provided by the AST node
            out.append({
                "text": "\n".join(lines[node.lineno - 1:node.end_lineno]), # the actual source code of the function/class, joined back into a single string
                "kind": type(node).__name__, # the type of the node, either FunctionDef or ClassDef
                "name": node.name, # the name of the function or class
            })
    return out


def chunking_strategy_compare():
    header("EXPERIMENT 3 — chunking_strategy_compare")
    print("Goal: see the actual difference in output, not just read about it.")
    print(f"Input: a {len(SAMPLE_MODULE)}-char Python module, chunk target size = 200 chars.\n")

    print("--- FIXED (cuts blindly every 200 chars) ---")
    for i, c in enumerate(fixed_chunk(SAMPLE_MODULE, 200)):
        print(f"  chunk {i} ({len(c)} chars): {c[:60]!r}...")
    print("  -> notice chunk boundaries land mid-docstring, mid-function. Unusable.\n")

    print("--- RECURSIVE (prefers blank lines, falls back gracefully) ---")
    for i, c in enumerate(recursive_chunk(SAMPLE_MODULE, 200)):
        print(f"  chunk {i} ({len(c)} chars): {c[:60]!r}...")
    print("  -> better, but still splits ConfigLoader's __init__ from its load() method.\n")

    print("--- STRUCTURAL / AST (respects function & class boundaries) ---")
    for c in structural_chunk_ast(SAMPLE_MODULE):
        print(f"  {c['kind']} '{c['name']}' ({len(c['text'])} chars) — kept whole")
    print("  -> ConfigLoader stays ONE chunk even though it's 417 chars, well over the")
    print("     200-char 'target'. Structural chunking ignores the size target when it")
    print("     would break a semantic unit. This is the strategy to use for code.")


# ---------------------------------------------------------------------------
# Experiment 4 — similarity metrics, normalization, and the anisotropy floor
# ---------------------------------------------------------------------------

def similarity_and_normalization():
    header("EXPERIMENT 4 — similarity_and_normalization")

    print("Part A: raw dot product and cosine can DISAGREE on ranking.\n")
    a = np.array([1.0, 0.0])
    b = np.array([0.9, 0.1])   # nearly same direction as a, small norm
    c = np.array([2.5, 2.5])   # more different direction, big norm

    def cos(x, y):
        return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))

    dot_ab, dot_ac = np.dot(a, b), np.dot(a, c)
    cos_ab, cos_ac = cos(a, b), cos(a, c)
    print(f"  raw dot(a,b)={dot_ab:.3f}  raw dot(a,c)={dot_ac:.3f}  -> dot prefers {'c' if dot_ac > dot_ab else 'b'}")
    print(f"  cos(a,b)={cos_ab:.3f}      cos(a,c)={cos_ac:.3f}      -> cosine prefers {'c' if cos_ac > cos_ab else 'b'}")
    print("  Disagreement! Raw dot product got fooled by c's larger magnitude.")
    print("  This is the 'long document wins by accident' bug from the chunking section.\n")

    print("Part B: after L2 normalization, dot product == cosine, exactly.\n")
    a_n, b_n, c_n = a / np.linalg.norm(a), b / np.linalg.norm(b), c / np.linalg.norm(c)
    dot_ab_n, dot_ac_n = np.dot(a_n, b_n), np.dot(a_n, c_n)
    print(f"  normalized dot(a,b)={dot_ab_n:.6f}  vs cos(a,b)={cos_ab:.6f}  equal: {np.isclose(dot_ab_n, cos_ab)}")
    print(f"  normalized dot(a,c)={dot_ac_n:.6f}  vs cos(a,c)={cos_ac:.6f}  equal: {np.isclose(dot_ac_n, cos_ac)}")
    print("  Now dot product ranks b above c too — agrees with cosine. This is why")
    print("  faiss.normalize_L2() + IndexFlatIP is the standard cosine recipe.\n")

    print("Part C: anisotropy — what does 'unrelated' actually score in real embeddings?")
    print("Embedding all 12 corpus documents once, measuring EVERY unrelated pair...\n")
    doc_texts = [d["text"] for d in CORPUS]
    doc_ids = [d["id"] for d in CORPUS]
    vecs = embed(doc_texts, task_type="RETRIEVAL_DOCUMENT")
    sims = cosine_matrix(vecs, vecs)

    # Genuinely unrelated pairs by inspection: code snippets vs unrelated issues/docs
    unrelated_pairs = [
        ("code-retry-logic", "readme-contributing"),
        ("code-cache-evict", "faq-versioning"),
        ("issue-4501", "readme-install"),
        ("code-config-loader", "faq-versioning"),
    ]
    scores = []
    for id_a, id_b in unrelated_pairs:
        i, j = doc_ids.index(id_a), doc_ids.index(id_b)
        s = sims[i, j]
        scores.append(s)
        print(f"  cosine({id_a}, {id_b}) = {s:.3f}   <- genuinely unrelated content")

    floor = np.mean(scores)
    print(f"\n  noise floor (mean unrelated-pair similarity): {floor:.3f}")
    print(f"  If this were 0, a threshold like 'score > 0.5' would mean something.")
    print(f"  It isn't 0 — so no absolute threshold is safe without measuring this first,")
    print(f"  on YOUR corpus, with YOUR model. Rank, don't threshold.")


# ---------------------------------------------------------------------------
# Experiment 5 — FAISS mechanics: build, persist, -1 sentinel, ID drift
# ---------------------------------------------------------------------------

def faiss_index_lifecycle():
    header("EXPERIMENT 5 — faiss_index_lifecycle")

    doc_texts = [d["text"] for d in CORPUS]
    doc_ids = [d["id"] for d in CORPUS]
    print(f"Embedding all {len(doc_texts)} corpus documents with RETRIEVAL_DOCUMENT...\n")
    vectors = embed(doc_texts, task_type="RETRIEVAL_DOCUMENT")
    faiss.normalize_L2(vectors)

    dim = vectors.shape[1] # the embedding dimension, needed to create the FAISS index
    index = faiss.IndexFlatIP(dim) # create a FAISS index that uses inner product (dot product) for similarity search
    index.add(vectors) # add the vectors to the index so that we can perform similarity searches on them

    # Create a mapping from FAISS index IDs to the original document chunks, so we can retrieve the text and metadata after searching
    # and here since the order of the vectors in the FAISS index corresponds to the order of the documents in CORPUS, we can just use the index as the key
    # but if we ever rebuild the index or shuffle the documents, we need to make sure this mapping stays consistent
    id_to_chunk = {i: CORPUS[i] for i in range(len(CORPUS))}
    print(f"index.ntotal = {index.ntotal}, dim = {dim}\n")
    # In short: normalize → build a flat inner-product index → dump all doc vectors in → 
    # keep a side-table to translate FAISS's plain integer ids back
    # into your real document ids/text, since FAISS has no concept of your string ids on its own.

    query_text = "why is memory usage climbing when I parse a big file"
    q_vec = embed([query_text], task_type="RETRIEVAL_QUERY")
    faiss.normalize_L2(q_vec)

    print(f"Query: {query_text!r}") 

    # Here D = distances, I = indices of the nearest neighbors in the index for the query vector
    D, I = index.search(q_vec, k=3)
    print("Top 3:")
    for rank, (idx, score) in enumerate(zip(I[0], D[0]), 1):
        # here zip means we are pairing each index with its corresponding score, and enumerate gives us the rank starting from 1
        # so for each of the top 3 results, we can print the rank, the score, and the corresponding document text
        # also, here rank, (idx, score) means that we are unpacking the tuple returned by zip into idx and score, and rank is just the enumeration index

        print(f"  {rank}. [{score:.3f}] {id_to_chunk[idx]['id']}: {id_to_chunk[idx]['text'][:70]}...")
        # print the rank, the score formatted to 3 decimal places, the document id, and the first 70 characters of the document text

    print("\n--- the -1 sentinel ---")
    D2, I2 = index.search(q_vec, k=20)  # only 12 docs exist
    print(f"asked for k=20 with only {index.ntotal} vectors -> raw ids: {I2[0]}")
    assert -1 in I2[0]
    safe = [id_to_chunk[i] for i in I2[0] if i != -1]
    print(f"filtered (the only safe way to use this): {len(safe)} real results kept\n")

    print("--- persistence round-trip ---")
    faiss.write_index(index, "/tmp/week2_lab.index")
    reloaded = faiss.read_index("/tmp/week2_lab.index")
    D3, I3 = reloaded.search(q_vec, k=3)
    assert np.array_equal(I, I3)
    print("wrote to disk, reloaded, same results. OK.\n")

    print("--- ID drift bug, reproduced on purpose ---")
    print("Simulate rebuilding id_to_chunk in a different order than the index holds")
    print("(e.g. you re-ran chunking with a different file order and forgot to")
    print("rebuild the FAISS index to match):")
    shuffled = [CORPUS[i] for i in [3, 1, 4, 0, 5, 2, 6, 7, 8, 9, 10, 11]]
    drifted_map = {i: shuffled[i] for i in range(len(CORPUS))}
    top_idx = I[0][0]
    print(f"  query was actually closest to: {id_to_chunk[top_idx]['id']}")
    print(f"  drifted map would report:      {drifted_map[top_idx]['id']}")
    print("  Same FAISS search, same top result — but the TEXT you'd hand the LLM")
    print("  is now wrong, silently, with zero errors anywhere in the pipeline.")
    print("  This is why the index and its metadata must be versioned together.")


# ---------------------------------------------------------------------------
# Experiment 6 — the actual deliverable: chunk -> embed -> retrieve -> generate
# ---------------------------------------------------------------------------

def end_to_end_rag(question: str = "why does memory keep growing when parsing files?"):
    header("EXPERIMENT 6 — end_to_end_rag")
    print("This is the Week 2 deliverable: the full pipeline, start to finish.\n")

    # 1. Chunk — structural for code, the whole text for short issue/doc snippets
    chunks, meta = [], []
    for doc in CORPUS:
        if doc["text"].lstrip().startswith(("def ", "class ", "import ")):
            for piece in structural_chunk_ast(doc["text"]):
                chunks.append(piece["text"])
                meta.append({"source": doc["id"], "kind": piece["kind"], "name": piece["name"]})
        else:
            chunks.append(doc["text"])
            meta.append({"source": doc["id"], "kind": "text", "name": doc["id"]})
    print(f"Step 1 — chunked {len(CORPUS)} documents into {len(chunks)} chunks.")

    # 2. Embed (asymmetric task_type) + normalize
    vectors = embed(chunks, task_type="RETRIEVAL_DOCUMENT")
    faiss.normalize_L2(vectors)
    print(f"Step 2 — embedded chunks, shape {vectors.shape}, normalized.")

    # 3. Index
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    id_to_chunk = {i: {"text": chunks[i], **meta[i]} for i in range(len(chunks))}
    print(f"Step 3 — built IndexFlatIP, ntotal={index.ntotal}.")

    # 4. Retrieve
    q_vec = embed([question], task_type="RETRIEVAL_QUERY")
    faiss.normalize_L2(q_vec)
    k = 4
    D, I = index.search(q_vec, k=k)
    retrieved = [id_to_chunk[i] for i in I[0] if i != -1]
    print(f"Step 4 — retrieved top {len(retrieved)} chunks for: {question!r}")
    for r, score in zip(retrieved, D[0]):
        print(f"    [{score:.3f}] ({r['source']}) {r['text'][:70]}...")

    # 5. Build prompt — retrieved text is CONDITIONING, not a lookup result
    context_block = "\n\n".join(f"[{r['source']}]\n{r['text']}" for r in retrieved)
    prompt = f"""Answer the question using only the context below.
If the context doesn't contain the answer, say so explicitly.

CONTEXT:
{context_block}

QUESTION: {question}
"""
    print("\nStep 5 — built the prompt (context + question, one string).")

    # 6. Generate
    response = client.models.generate_content(model=GEN_MODEL, contents=prompt)
    print("\nStep 6 — generated answer:\n")
    print(response.text)
    print("\nNotice: the answer is synthesized from multiple chunks (the issue AND")
    print("the cache code), reworded, and focused on THIS question — not a copy of")
    print("any single stored chunk. That synthesis is what RAG buys you over search.")


# ---------------------------------------------------------------------------

EXPERIMENTS = {
    # 1: embedding_shape_demo,
    # 2: task_type_ablation,
    # 3: chunking_strategy_compare,
    4: similarity_and_normalization,
    5: faiss_index_lifecycle,
    6: end_to_end_rag,
}

if __name__ == "__main__":
    if len(sys.argv) > 1:
        EXPERIMENTS[int(sys.argv[1])]()
    else:
        for n in sorted(EXPERIMENTS):
            EXPERIMENTS[n]()