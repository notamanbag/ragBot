"""End-to-end RAG pipeline combining retrieval, generation, and telemetry tracking.

Usage:
    python -m src.pipeline --mode v2 --query "What is the waiting period for pre-existing diseases in Care Ultimate Care?"
    python -m src.pipeline --mode v1 --query "What is the room rent limit in Star Super Star?"
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, Optional, Sequence

from openai import OpenAI

from src.config import (
    CHUNKS_PATH,
    EMBEDDINGS_PATH,
    TOP_K,
    ConfigError,
    Settings,
    load_settings,
)
from src.generator import AnswerGenerator
from src.retriever import PolicyRetriever


class RAGPipeline:
    """Coordinates query retrieval, answer generation, cost, and latency tracking."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        client: Optional[OpenAI] = None,
        chunks_path=CHUNKS_PATH,
        embeddings_path=EMBEDDINGS_PATH,
    ) -> None:
        self.settings = settings or load_settings(require_api_key=True)
        if client is None:
            client_kwargs: Dict[str, Any] = {"api_key": self.settings.api_key}
            if self.settings.base_url:
                client_kwargs["base_url"] = self.settings.base_url
            client = OpenAI(**client_kwargs)
        self.client = client
        self.retriever = PolicyRetriever(
            settings=self.settings,
            client=self.client,
            chunks_path=chunks_path,
            embeddings_path=embeddings_path,
        )
        self.generator = AnswerGenerator(settings=self.settings, client=self.client)

    def run(
        self,
        query: str,
        mode: str = "v2",
        top_k: int = TOP_K,
    ) -> Dict[str, Any]:
        """Run one query through retrieve -> generate and return a structured trace dict."""
        retrieval = self.retriever.retrieve(query=query, mode=mode, top_k=top_k)
        generation = self.generator.generate(
            query=query,
            chunks=retrieval.chunks,
            mode=mode,
            intent=retrieval.intent,
        )

        total_tokens = retrieval.embedding_tokens + generation.total_tokens
        total_cost_usd = retrieval.embedding_cost_usd + generation.cost_usd
        total_cost_inr = retrieval.embedding_cost_inr + generation.cost_inr
        total_latency_sec = retrieval.latency_sec + generation.latency_sec

        retrieved_summary = [
            {
                "chunk_id": c["chunk_id"],
                "insurer": c["insurer"],
                "plan": c["plan"],
                "doc_type": c["doc_type"],
                "page_number": c["page_number"],
                "score": c["score"],
                "has_table": c["has_table"],
                "text": c["text"],
            }
            for c in retrieval.chunks
        ]

        return {
            "query": query,
            "mode": mode,
            "intent": retrieval.intent,
            "insurer_filter": retrieval.insurer_filter,
            "answer": generation.answer,
            "retrieved_chunks": retrieved_summary,
            "usage": {
                "embedding_tokens": retrieval.embedding_tokens,
                "prompt_tokens": generation.prompt_tokens,
                "completion_tokens": generation.completion_tokens,
                "total_tokens": total_tokens,
                "cost_usd": round(total_cost_usd, 8),
                "cost_inr": round(total_cost_inr, 6),
                "usd_to_inr_rate": self.settings.usd_to_inr,
                "retrieval_latency_sec": round(retrieval.latency_sec, 4),
                "generation_latency_sec": round(generation.latency_sec, 4),
                "latency_sec": round(total_latency_sec, 4),
            },
        }


def format_cli_output(result: Dict[str, Any]) -> str:
    """Format a pipeline trace for human-readable CLI output."""
    usage = result["usage"]
    lines = [
        f"Mode           : {result['mode']}",
        f"Intent         : {result['intent'] or 'n/a (baseline)'}",
        f"Insurer filter : {result['insurer_filter'] or 'none'}",
        "",
        "Answer:",
        result["answer"],
        "",
        "Top Retrieved Chunks:",
    ]
    for idx, chunk in enumerate(result["retrieved_chunks"], start=1):
        lines.append(
            f"  {idx}. insurer={chunk['insurer']} | plan={chunk['plan']} | "
            f"doc_type={chunk['doc_type']} | page={chunk['page_number']} | "
            f"score={chunk['score']:.4f}"
        )

    lines.extend(
        [
            "",
            "Telemetry:",
            f"  Tokens  : emb={usage['embedding_tokens']}, "
            f"prompt={usage['prompt_tokens']}, "
            f"completion={usage['completion_tokens']}, "
            f"total={usage['total_tokens']}",
            f"  Cost    : ${usage['cost_usd']:.6f} USD "
            f"(₹{usage['cost_inr']:.4f} INR @ {usage['usd_to_inr_rate']:.0f}/USD)",
            f"  Latency : {usage['latency_sec']:.3f}s "
            f"(retrieve={usage['retrieval_latency_sec']:.3f}s, "
            f"generate={usage['generation_latency_sec']:.3f}s)",
        ]
    )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Indian health insurance policy RAG pipeline."
    )
    parser.add_argument(
        "--mode",
        choices=("v1", "v2"),
        default="v2",
        help="Pipeline mode: v1 (baseline) or v2 (improved with intent routing & refusal).",
    )
    parser.add_argument(
        "--query",
        required=True,
        help="Question to ask about the health insurance policy documents.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help="Number of chunks to retrieve (default: 5).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output the full structured trace as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        pipeline = RAGPipeline()
        result = pipeline.run(query=args.query, mode=args.mode, top_k=args.top_k)
    except (FileNotFoundError, ConfigError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(format_cli_output(result))


if __name__ == "__main__":
    main()
