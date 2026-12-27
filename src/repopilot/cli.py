"""Command line: `repopilot index <folder>` and `repopilot ask "question"`."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from repopilot.config import ConfigError, get_retrieval_settings, get_settings
from repopilot.ingest.chunking import chunk_documents
from repopilot.ingest.loader import load_markdown
from repopilot.llm.client import LLM, GeminiLLM
from repopilot.rag import answer
from repopilot.retrieval.embeddings import Embedder, SentenceTransformerEmbedder
from repopilot.retrieval.index import IndexMismatchError, VectorIndex


def main(
    argv: Sequence[str] | None = None,
    *,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
) -> int:
    # `embedder` and `llm` are injectable so tests run the real commands without a model.
    parser = argparse.ArgumentParser(prog="repopilot")
    commands = parser.add_subparsers(dest="command", required=True)
    index_cmd = commands.add_parser("index", help="build the search index from Markdown files")
    index_cmd.add_argument("folder", type=Path)
    ask_cmd = commands.add_parser("ask", help="answer a question from the indexed docs")
    ask_cmd.add_argument("question")
    ask_cmd.add_argument("-k", type=int, help="number of chunks to retrieve")
    args = parser.parse_args(argv)

    try:
        settings = get_retrieval_settings()
        embedder = embedder or SentenceTransformerEmbedder(settings.embedding_model)
        if args.command == "index":
            documents = load_markdown(args.folder)
            chunks = chunk_documents(documents, settings.chunk_size, settings.chunk_overlap)
            VectorIndex.build(chunks, embedder).save(settings.index_dir)
            print(
                f"Indexed {len(documents)} documents as {len(chunks)} chunks "
                f"with {embedder.name} into {settings.index_dir}"
            )
        else:
            index = VectorIndex.load(settings.index_dir)
            # The API key is needed only here, when a real model is about to be called.
            llm = llm or GeminiLLM(get_settings())
            result = answer(args.question, index, embedder, llm, args.k or settings.top_k)
            print(result.response.text, "\n\nSources:")
            for number in result.cited:
                if 1 <= number <= len(result.sources):
                    source = result.sources[number - 1]
                    print(f"  [{number}] {source.chunk.id}  (score {source.score:.3f})")
                else:
                    print(f"  [{number}] matches no retrieved chunk")
            usage = result.response
            print(
                f"\nmodel={usage.model} prompt={result.prompt_version} "
                f"tokens: input={usage.input_tokens} output={usage.output_tokens} "
                f"thinking={usage.thinking_tokens}"
            )
    except (ConfigError, FileNotFoundError, IndexMismatchError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
