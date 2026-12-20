"""Cosine-similarity vector retriever with v1 (baseline) and v2 (intent-aware) modes."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from openai import OpenAI

from src.config import (
    CHUNKS_PATH,
    EMBEDDINGS_PATH,
    TOP_K,
    Settings,
    convert_usd_to_inr,
    estimate_cost_usd,
)

# Regex patterns with word boundaries to avoid false positives (e.g. "healthcare", "daycare", "start").
_INSURER_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "care",
        re.compile(r"\b(care\s+health|ultimate\s+care|care)\b", re.IGNORECASE),
    ),
    (
        "star",
        re.compile(r"\b(star\s+health|super\s+star|star)\b", re.IGNORECASE),
    ),
    (
        "hdfc",
        re.compile(
            r"\b(hdfc\s+ergo|hdfc|optima\s+super\s+secure|optima\s+secure\+?)\b",
            re.IGNORECASE,
        ),
    ),
]

_CUSTOMER_SPECIFIC_PATTERN = re.compile(
    r"\b("
    r"my\s+(policy|plan|sum\s+insured|si|premium|deductible|co-?pay|copay|"
    r"waiting\s+period|claim|renewal|zone|schedule|coverage|limit|bonus|ncb|"
    r"room\s+rent|sub-?limit|policy\s+schedule|opted\s+option|city|family)|"
    r"what\s+is\s+my|"
    r"how\s+much\s+(will|do|did|should)\s+i|"
    r"am\s+i\s+covered|"
    r"do\s+i\s+have|"
    r"for\s+my\s+|"
    r"under\s+my\s+|"
    r"my\s+exact|"
    r"on\s+my\s+|"
    r"i\s+opted|"
    r"i\s+selected|"
    r"i\s+purchased|"
    r"my\s+policy\s+number|"
    r"specific\s+to\s+my"
    r")\b",
    re.IGNORECASE,
)

_NUMERIC_LIMIT_PATTERN = re.compile(
    r"\b("
    r"how\s+much|how\s+many|what\s+is\s+the\s+(limit|cap|maximum|minimum|amount|"
    r"percentage|percent|waiting\s+period|grace\s+period|free-?look|room\s+rent|"
    r"ambulance|ayush|maternity|deductible|co-?pay|copay|bonus|ncb|discount|"
    r"sum\s+insured|sub-?limit|multiplier|restoration|check-?up|period)|"
    r"limit|sub-?limit|cap|maximum|minimum|percentage|percent|%|"
    r"days|months|years|hours|number\s+of|inr|rs\.?|rupees|₹|"
    r"waiting\s+period|grace\s+period|free-?look|room\s+rent|icu|"
    r"ambulance|air\s+ambulance|pre-?hospital\w*|post-?hospital\w*|"
    r"cumulative\s+bonus|no\s+claim\s+bonus|ncb|co-?pay|copay|deductible|"
    r"domiciliary|organ\s+donor|bariatric|ayush|maternity|restoration|refill|"
    r"health\s+check|secure\s+benefit|plus\s+benefit|protect\s+benefit|multiplier|"
    r"survival\s+period|moratorium"
    r")\b",
    re.IGNORECASE,
)


def detect_insurer(query: str) -> Optional[str]:
    """Detect whether the query explicitly names one of the supported insurers."""
    # Check multi-word plan/brand matches first via ordered patterns
    for insurer, pattern in _INSURER_PATTERNS:
        if pattern.search(query):
            # Guard against standalone common English word "care" in medical context
            if insurer == "care":
                if re.search(
                    r"\b(care\s+health|ultimate\s+care|care\s+policy|care\s+plan|care's|in\s+care|under\s+care|for\s+care|from\s+care|with\s+care)\b",
                    query,
                    re.IGNORECASE,
                ):
                    return "care"
                # If "care" only appears as e.g. "home care" / "critical care" / "day care", skip
                stripped = re.sub(
                    r"\b(home|day|critical|intensive|medical|nursing|preventive|"
                    r"palliative|emergency|primary|patient|maternity|dental|eye|post|pre)\s+care\b",
                    "",
                    query,
                    flags=re.IGNORECASE,
                )
                if re.search(r"\bcare\b", stripped, re.IGNORECASE):
                    return "care"
                continue
            return insurer
    return None


def classify_intent(query: str) -> str:
    """Classify a user query into numeric_limit, coverage_clause, or customer_specific."""
    if _CUSTOMER_SPECIFIC_PATTERN.search(query):
        return "customer_specific"
    if _NUMERIC_LIMIT_PATTERN.search(query):
        return "numeric_limit"
    return "coverage_clause"


def cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a 1D query vector and a 2D matrix."""
    q = np.asarray(query_vec, dtype=np.float32)
    m = np.asarray(matrix, dtype=np.float32)

    q_norm = np.linalg.norm(q)
    if q_norm == 0.0:
        return np.zeros(m.shape[0], dtype=np.float32)

    m_norms = np.linalg.norm(m, axis=1)
    safe_norms = np.where(m_norms == 0.0, 1.0, m_norms)
    scores = (m @ q) / (safe_norms * q_norm)
    scores = np.where(m_norms == 0.0, 0.0, scores)
    return scores.astype(np.float32)


@dataclass
class RetrievalResult:
    """Result container returned by PolicyRetriever.retrieve."""

    chunks: List[Dict[str, Any]]
    intent: Optional[str]
    insurer_filter: Optional[str]
    embedding_tokens: int
    embedding_cost_usd: float
    embedding_cost_inr: float
    latency_sec: float


class PolicyRetriever:
    """Loads local chunks.json + embeddings.npy and retrieves top-k chunks."""

    def __init__(
        self,
        settings: Settings,
        client: OpenAI,
        chunks_path: Path = CHUNKS_PATH,
        embeddings_path: Path = EMBEDDINGS_PATH,
    ) -> None:
        if not chunks_path.is_file() or not embeddings_path.is_file():
            raise FileNotFoundError(
                f"Index files not found at {chunks_path.parent}. "
                "Run `python -m src.ingest` first to build chunks.json and embeddings.npy."
            )

        self.settings = settings
        self.client = client
        self.chunks: List[Dict[str, Any]] = json.loads(
            chunks_path.read_text(encoding="utf-8")
        )
        self.embeddings: np.ndarray = np.load(embeddings_path).astype(np.float32)

        if self.embeddings.ndim != 2 or self.embeddings.shape[0] != len(self.chunks):
            raise RuntimeError(
                f"Index shape mismatch: embeddings shape={self.embeddings.shape}, "
                f"chunks count={len(self.chunks)}. Rebuild with `python -m src.ingest --force`."
            )

    def embed_query(self, query: str) -> Tuple[np.ndarray, int]:
        """Embed a single query string and return (vector, total_tokens)."""
        response = self.client.embeddings.create(
            model=self.settings.embedding_model,
            input=[query],
        )
        vec = np.asarray(response.data[0].embedding, dtype=np.float32)
        tokens = int(response.usage.total_tokens) if response.usage else 0
        return vec, tokens

    def _select_top_k(
        self,
        scores: np.ndarray,
        mode: str,
        intent: Optional[str],
        insurer_filter: Optional[str],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """Rank candidate indices according to v1 or v2 retrieval rules."""
        indices = list(range(len(self.chunks)))

        if mode == "v2" and insurer_filter:
            filtered = [i for i in indices if self.chunks[i].get("insurer") == insurer_filter]
            if filtered:
                indices = filtered

        if mode == "v2" and intent == "numeric_limit":
            # Prioritize cis and brochure chunks while preserving raw cosine similarity score.
            indices.sort(
                key=lambda i: (
                    1 if self.chunks[i].get("doc_type") in ("cis", "brochure") else 0,
                    float(scores[i]),
                ),
                reverse=True,
            )
        else:
            indices.sort(key=lambda i: float(scores[i]), reverse=True)

        selected: List[Dict[str, Any]] = []
        for idx in indices[:top_k]:
            chunk = self.chunks[idx]
            selected.append(
                {
                    "chunk_id": chunk.get("chunk_id"),
                    "insurer": chunk.get("insurer"),
                    "plan": chunk.get("plan"),
                    "doc_type": chunk.get("doc_type"),
                    "page_number": chunk.get("page_number"),
                    "score": round(float(scores[idx]), 6),
                    "source_file": chunk.get("source_file"),
                    "has_table": bool(chunk.get("has_table", False)),
                    "text": chunk.get("text", ""),
                }
            )
        return selected

    def retrieve(
        self,
        query: str,
        mode: str = "v2",
        top_k: int = TOP_K,
    ) -> RetrievalResult:
        """Retrieve top_k chunks for the query in v1 (baseline) or v2 (improved) mode."""
        if mode not in ("v1", "v2"):
            raise ValueError(f"Invalid mode {mode!r}. Expected 'v1' or 'v2'.")

        start_time = time.perf_counter()
        query_vec, emb_tokens = self.embed_query(query)
        scores = cosine_similarity(query_vec, self.embeddings)

        intent: Optional[str] = None
        insurer_filter: Optional[str] = None
        if mode == "v2":
            intent = classify_intent(query)
            insurer_filter = detect_insurer(query)

        selected = self._select_top_k(
            scores=scores,
            mode=mode,
            intent=intent,
            insurer_filter=insurer_filter,
            top_k=top_k,
        )
        latency_sec = time.perf_counter() - start_time

        cost_usd = estimate_cost_usd(
            model=self.settings.embedding_model,
            input_tokens=emb_tokens,
            output_tokens=0,
            input_price_override=self.settings.embedding_price_per_1m,
        )
        cost_inr = convert_usd_to_inr(cost_usd, self.settings.usd_to_inr)

        return RetrievalResult(
            chunks=selected,
            intent=intent,
            insurer_filter=insurer_filter,
            embedding_tokens=emb_tokens,
            embedding_cost_usd=cost_usd,
            embedding_cost_inr=cost_inr,
            latency_sec=latency_sec,
        )
