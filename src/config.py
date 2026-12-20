"""Configuration, constants, pricing, and environment loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

# Paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
INDEX_DIR: Path = DATA_DIR / "index"
CHUNKS_PATH: Path = INDEX_DIR / "chunks.json"
EMBEDDINGS_PATH: Path = INDEX_DIR / "embeddings.npy"

EVAL_DIR: Path = PROJECT_ROOT / "eval"
EVAL_QUESTIONS_PATH: Path = EVAL_DIR / "eval_questions.json"
EVAL_RESULTS_DIR: Path = EVAL_DIR / "results"
EVAL_LOG_PATH: Path = EVAL_RESULTS_DIR / "eval_log.json"
EVAL_SUMMARY_PATH: Path = EVAL_RESULTS_DIR / "summary.md"

ENV_PATH: Path = PROJECT_ROOT / ".env"

# Domain constraints
REQUIRED_PDFS: Tuple[str, ...] = (
    "care_ultimate_care_wording.pdf",
    "care_ultimate_care_cis.pdf",
    "star_super_star_wording.pdf",
    "star_super_star_cis.pdf",
    "hdfc_optima_super_secure_wording.pdf",
    "hdfc_optima_secure_plus_brochure.pdf",
)

ALLOWED_INSURERS: Tuple[str, ...] = ("care", "star", "hdfc")
ALLOWED_DOC_TYPES: Tuple[str, ...] = ("wording", "cis", "brochure")

# Chunking & retrieval defaults
CHUNK_MIN_TOKENS: int = 500
CHUNK_TARGET_TOKENS: int = 600
CHUNK_MAX_TOKENS: int = 700
CHUNK_OVERLAP_TOKENS: int = 80
TOP_K: int = 5

# Refusal message (must match exactly in v2 mode)
REFUSAL_PREFIX: str = (
    "REFUSAL: This limit depends on the individual customer's Policy Schedule "
    "and is not fixed in the public document."
)

# Currency conversion
USD_TO_INR: float = 104.0

# Known model pricing in USD per 1,000,000 tokens: (input_price, output_price)
MODEL_PRICING_PER_1M_USD: Dict[str, Tuple[float, float]] = {
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
    "text-embedding-ada-002": (0.10, 0.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
}

_PLACEHOLDER_KEYS = {
    "",
    "your_api_key_here",
    "your-openai-api-key",
    "sk-your-key-here",
    "sk-...",
}


class ConfigError(RuntimeError):
    """Raised when required configuration or input files are missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables and .env."""

    api_key: str
    embedding_model: str
    chat_model: str
    base_url: Optional[str]
    usd_to_inr: float
    chat_input_price_per_1m: Optional[float]
    chat_output_price_per_1m: Optional[float]
    embedding_price_per_1m: Optional[float]


def _parse_optional_float(name: str) -> Optional[float]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be a number, got: {raw!r}") from exc


def load_settings(require_api_key: bool = True) -> Settings:
    """Load settings from .env and process environment."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if require_api_key and api_key.lower() in _PLACEHOLDER_KEYS:
        raise ConfigError(
            "Missing OPENAI_API_KEY. Copy .env.example to .env at "
            f"{ENV_PATH} and set a valid OPENAI_API_KEY before running this command."
        )

    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip()
    chat_model = os.getenv("CHAT_MODEL", "gpt-4o-mini").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None

    usd_to_inr_raw = _parse_optional_float("USD_TO_INR")
    usd_to_inr = usd_to_inr_raw if usd_to_inr_raw is not None else USD_TO_INR

    return Settings(
        api_key=api_key,
        embedding_model=embedding_model,
        chat_model=chat_model,
        base_url=base_url,
        usd_to_inr=usd_to_inr,
        chat_input_price_per_1m=_parse_optional_float("CHAT_INPUT_PRICE_PER_1M_USD"),
        chat_output_price_per_1m=_parse_optional_float("CHAT_OUTPUT_PRICE_PER_1M_USD"),
        embedding_price_per_1m=_parse_optional_float("EMBEDDING_PRICE_PER_1M_USD"),
    )


def check_required_pdfs(raw_dir: Optional[Path] = None) -> List[Path]:
    """Verify all required PDF files exist in data/raw/ and return their paths."""
    target_dir = raw_dir or RAW_DIR
    if not target_dir.exists():
        missing = list(REQUIRED_PDFS)
    else:
        missing = [name for name in REQUIRED_PDFS if not (target_dir / name).is_file()]

    if missing:
        bullet_list = "\n".join(f"  - {target_dir / name}" for name in missing)
        raise FileNotFoundError(
            "Required policy PDF file(s) missing from data/raw/:\n"
            f"{bullet_list}\n"
            "Place all 6 required PDF files in data/raw/ and re-run `python -m src.ingest`."
        )

    return [target_dir / name for name in REQUIRED_PDFS]


def parse_pdf_metadata(filename: str) -> Dict[str, str]:
    """Parse insurer, plan, and doc_type from a standardized PDF filename.

    Expected format: <insurer>_<plan_words>_<doc_type>.pdf
    Example: care_ultimate_care_cis.pdf -> insurer='care', plan='ultimate_care', doc_type='cis'
    """
    stem = Path(filename).stem.lower()
    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(
            f"Invalid PDF filename format: {filename!r}. "
            "Expected <insurer>_<plan>_<doc_type>.pdf."
        )

    insurer = parts[0]
    doc_type = parts[-1]
    plan = "_".join(parts[1:-1])

    if insurer not in ALLOWED_INSURERS:
        raise ValueError(
            f"Invalid insurer {insurer!r} in {filename!r}. Allowed: {ALLOWED_INSURERS}."
        )
    if doc_type not in ALLOWED_DOC_TYPES:
        raise ValueError(
            f"Invalid doc_type {doc_type!r} in {filename!r}. Allowed: {ALLOWED_DOC_TYPES}."
        )

    return {
        "insurer": insurer,
        "plan": plan,
        "doc_type": doc_type,
        "source_file": Path(filename).name,
    }


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int = 0,
    input_price_override: Optional[float] = None,
    output_price_override: Optional[float] = None,
) -> float:
    """Compute estimated USD cost for a model call given token counts."""
    default_in, default_out = MODEL_PRICING_PER_1M_USD.get(model, (0.0, 0.0))
    in_price = input_price_override if input_price_override is not None else default_in
    out_price = output_price_override if output_price_override is not None else default_out
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000.0


def convert_usd_to_inr(amount_usd: float, rate: float = USD_TO_INR) -> float:
    """Convert a USD amount to INR using the configured exchange rate."""
    return amount_usd * rate
