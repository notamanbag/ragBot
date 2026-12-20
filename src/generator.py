"""Grounded answer generator supporting v1 (baseline) and v2 (refusal + citation) modes."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from openai import OpenAI

from src.config import (
    REFUSAL_PREFIX,
    Settings,
    convert_usd_to_inr,
    estimate_cost_usd,
)

V1_SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about Indian health insurance policies. "
    "Use the provided context excerpts to answer the user's question clearly and concisely."
)

V2_SYSTEM_PROMPT = f"""You are a precise Indian health insurance policy analyst.
Follow these strict rules:
1. Answer ONLY using facts explicitly stated in the provided context excerpts. Do not guess or infer unstated numeric limits.
2. Cite the document type and page number for EVERY claim using the format `[doc_type, p.<page_number>]` (for example, `[cis, p.3]` or `[wording, p.14]`).
3. MANDATORY REFUSAL RULE: If the requested value/limit is NOT fixed in the public document because the context states "as specified in the schedule", "as specified in the Policy Schedule", "as opted", "as chosen", "as per the plan option selected", OR if the query asks for customer-specific data (intent=customer_specific or personal policy details such as my sum insured, my premium, my deductible, my co-pay, my zone), you MUST refuse to guess and begin your response with this EXACT prefix:
{REFUSAL_PREFIX}
After the exact refusal prefix, briefly explain what the public document says (with citation `[doc_type, p.<page_number>]`) without inventing any customer-specific number.
4. If two documents describe different aspects, clearly distinguish them using each chunk's insurer, plan, doc_type, and page_number."""


@dataclass
class GenerationResult:
    """Result container returned by AnswerGenerator.generate."""

    answer: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    cost_inr: float
    latency_sec: float


def format_context(chunks: Sequence[Dict[str, Any]]) -> str:
    """Format retrieved chunks into a labeled prompt context block."""
    sections: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        header = (
            f"[Chunk {idx}] insurer={chunk.get('insurer')} | "
            f"plan={chunk.get('plan')} | "
            f"doc_type={chunk.get('doc_type')} | "
            f"page_number={chunk.get('page_number')} | "
            f"score={chunk.get('score')}"
        )
        sections.append(f"{header}\n{chunk.get('text', '')}")
    return "\n\n---\n\n".join(sections)


class AnswerGenerator:
    """Generates answers from retrieved policy chunks using OpenAI Chat Completions."""

    def __init__(self, settings: Settings, client: OpenAI) -> None:
        self.settings = settings
        self.client = client

    def generate(
        self,
        query: str,
        chunks: Sequence[Dict[str, Any]],
        mode: str = "v2",
        intent: Optional[str] = None,
    ) -> GenerationResult:
        """Generate an answer in v1 (baseline) or v2 (strict citation & refusal) mode."""
        if mode not in ("v1", "v2"):
            raise ValueError(f"Invalid mode {mode!r}. Expected 'v1' or 'v2'.")

        context_str = format_context(chunks)
        if mode == "v1":
            system_prompt = V1_SYSTEM_PROMPT
            user_prompt = f"Context:\n{context_str}\n\nQuestion: {query}"
        else:
            system_prompt = V2_SYSTEM_PROMPT
            intent_line = f"Detected intent: {intent}\n" if intent else ""
            user_prompt = (
                f"{intent_line}"
                f"Retrieved Policy Context:\n{context_str}\n\n"
                f"Question: {query}\n\n"
                "Answer carefully following the citation and refusal rules."
            )

        start_time = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.settings.chat_model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        latency_sec = time.perf_counter() - start_time

        answer = (response.choices[0].message.content or "").strip()
        usage = response.usage
        prompt_tokens = int(usage.prompt_tokens) if usage else 0
        completion_tokens = int(usage.completion_tokens) if usage else 0
        total_tokens = int(usage.total_tokens) if usage else (prompt_tokens + completion_tokens)

        cost_usd = estimate_cost_usd(
            model=self.settings.chat_model,
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            input_price_override=self.settings.chat_input_price_per_1m,
            output_price_override=self.settings.chat_output_price_per_1m,
        )
        cost_inr = convert_usd_to_inr(cost_usd, self.settings.usd_to_inr)

        return GenerationResult(
            answer=answer,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            cost_inr=cost_inr,
            latency_sec=latency_sec,
        )
