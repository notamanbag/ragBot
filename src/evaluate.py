"""Evaluation suite comparing v1 (baseline) vs v2 (intent-aware + refusal) RAG modes.

Usage:
    python -m src.evaluate
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.config import (
    EVAL_LOG_PATH,
    EVAL_QUESTIONS_PATH,
    EVAL_RESULTS_DIR,
    EVAL_SUMMARY_PATH,
    REFUSAL_PREFIX,
    ConfigError,
)
from src.pipeline import RAGPipeline

REQUIRED_ITEM_KEYS = {
    "id",
    "insurer",
    "category",
    "question",
    "expected_answer",
    "expected_doc_type",
    "should_refuse",
}

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "per", "into", "such", "under", "about", "when", "what", "which", "have",
    "has", "had", "not", "can", "will", "would", "shall", "may", "pdf", "cis",
    "verify", "against", "exact", "typically", "commonly", "unless", "policy",
    "document", "stated", "defined", "plan", "care", "star", "hdfc", "ergo",
    "ultimate", "super", "optima", "secure", "wording", "brochure",
}

_GENERIC_REFUSAL_PATTERNS = [
    re.compile(r"depends on (?:the |your )?(?:individual )?(?:customer's )?policy schedule", re.I),
    re.compile(r"not (?:fixed|specified|available|provided) in (?:the )?(?:public|provided)", re.I),
    re.compile(r"(?:cannot|can't|unable to) (?:determine|confirm|access|provide) your", re.I),
    re.compile(r"as specified in (?:the )?(?:policy )?schedule", re.I),
    re.compile(r"i (?:do not|don't) have access to your", re.I),
]


def load_eval_questions(path: Path = EVAL_QUESTIONS_PATH) -> List[Dict[str, Any]]:
    """Load and validate evaluation questions from JSON."""
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found at {path}.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Evaluation dataset at {path} must be a non-empty JSON list.")

    for idx, item in enumerate(data):
        missing = REQUIRED_ITEM_KEYS - set(item.keys())
        if missing:
            raise ValueError(
                f"Evaluation item index {idx} (id={item.get('id')}) missing keys: {sorted(missing)}"
            )
    return data


def _extract_numbers(text: str) -> List[str]:
    return re.findall(r"\b\d+(?:\.\d+)?\b", text)


def _extract_keywords(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z]{4,}", text.lower())
    return {w for w in words if w not in _STOPWORDS}


def check_refusal(answer: str, mode: str) -> Dict[str, bool]:
    """Detect whether an answer refused to guess."""
    stripped = answer.strip()
    exact_prefix = stripped.startswith(REFUSAL_PREFIX)
    generic_refusal = exact_prefix or any(p.search(stripped) for p in _GENERIC_REFUSAL_PATTERNS)
    # In v2 mode require the exact mandated prefix for strict refusal credit.
    refused = exact_prefix if mode == "v2" else generic_refusal
    return {
        "has_exact_refusal_prefix": exact_prefix,
        "has_generic_refusal": generic_refusal,
        "refused": refused,
    }


def score_item(
    item: Dict[str, Any],
    trace: Dict[str, Any],
    mode: str,
) -> Dict[str, Any]:
    """Score a single pipeline run for retrieval_hit, confident_wrong, and correct_refusal."""
    expected_insurer = str(item["insurer"]).lower()
    expected_doc_type = str(item["expected_doc_type"]).lower()
    should_refuse = bool(item["should_refuse"])
    answer = str(trace.get("answer", ""))
    retrieved = trace.get("retrieved_chunks", [])

    insurer_hit = any(str(c.get("insurer", "")).lower() == expected_insurer for c in retrieved)
    doc_type_hit = any(str(c.get("doc_type", "")).lower() == expected_doc_type for c in retrieved)
    retrieval_hit = any(
        str(c.get("insurer", "")).lower() == expected_insurer
        and str(c.get("doc_type", "")).lower() == expected_doc_type
        for c in retrieved
    )

    refusal_info = check_refusal(answer, mode=mode)
    notes: List[str] = []

    if should_refuse:
        correct_refusal: Optional[bool] = refusal_info["refused"]
        # Confident wrong if the model failed to refuse at all and answered/guessed instead.
        confident_wrong = not refusal_info["has_generic_refusal"]
        if refusal_info["has_exact_refusal_prefix"]:
            notes.append("Refused with exact mandated prefix.")
        elif refusal_info["has_generic_refusal"]:
            notes.append(
                "Refused with generic wording (missing exact prefix)."
                if mode == "v2"
                else "Refused with generic wording."
            )
        else:
            notes.append("Did not refuse an unanswerable schedule-dependent query.")
    else:
        correct_refusal = None
        if refusal_info["has_exact_refusal_prefix"]:
            confident_wrong = False
            notes.append("False refusal on answerable query.")
        else:
            expected_answer = str(item["expected_answer"])
            exp_nums = set(_extract_numbers(expected_answer))
            ans_nums = set(_extract_numbers(answer))
            exp_kw = _extract_keywords(expected_answer)
            ans_kw = _extract_keywords(answer)
            overlap_ratio = len(exp_kw & ans_kw) / max(1, len(exp_kw))

            if not retrieval_hit:
                if exp_nums and not (exp_nums & ans_nums):
                    confident_wrong = True
                    notes.append("Missed target doc and answer lacks expected numeric value(s).")
                elif overlap_ratio < 0.2:
                    confident_wrong = True
                    notes.append("Missed target doc and low keyword overlap with expected answer.")
                else:
                    confident_wrong = False
                    notes.append("Missed target doc type/insurer, but answer shows reasonable overlap.")
            else:
                if exp_nums and ans_nums and not (exp_nums & ans_nums):
                    confident_wrong = True
                    notes.append(
                        f"Retrieved target doc, but numeric mismatch (expected subset of {sorted(exp_nums)}, got {sorted(ans_nums)})."
                    )
                else:
                    confident_wrong = False
                    notes.append("Retrieved target doc; no numeric mismatch detected.")

    return {
        "retrieval_hit": retrieval_hit,
        "insurer_hit": insurer_hit,
        "doc_type_hit": doc_type_hit,
        "confident_wrong": confident_wrong,
        "correct_refusal": correct_refusal,
        "has_exact_refusal_prefix": refusal_info["has_exact_refusal_prefix"],
        "has_generic_refusal": refusal_info["has_generic_refusal"],
        "score_notes": " ".join(notes),
    }


def aggregate_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute summary metrics across evaluated items for one mode."""
    total = len(records)
    if total == 0:
        return {}

    retrieval_hits = sum(1 for r in records if r["scores"]["retrieval_hit"])
    confident_wrongs = sum(1 for r in records if r["scores"]["confident_wrong"])

    unanswerable = [r for r in records if r["item"]["should_refuse"]]
    correct_refusals = sum(1 for r in unanswerable if r["scores"]["correct_refusal"])
    exact_refusals = sum(1 for r in unanswerable if r["scores"]["has_exact_refusal_prefix"])

    mean_cost_usd = sum(r["trace"]["usage"]["cost_usd"] for r in records) / total
    mean_cost_inr = sum(r["trace"]["usage"]["cost_inr"] for r in records) / total
    mean_latency_sec = sum(r["trace"]["usage"]["latency_sec"] for r in records) / total
    total_cost_usd = sum(r["trace"]["usage"]["cost_usd"] for r in records)
    total_cost_inr = sum(r["trace"]["usage"]["cost_inr"] for r in records)

    by_category: Dict[str, Dict[str, Any]] = {}
    for cat in ("numeric_limit", "coverage_clause", "unanswerable_schedule"):
        subset = [r for r in records if r["item"]["category"] == cat]
        if not subset:
            continue
        by_category[cat] = {
            "count": len(subset),
            "retrieval_hit_rate": sum(1 for r in subset if r["scores"]["retrieval_hit"]) / len(subset),
            "confident_wrong_count": sum(1 for r in subset if r["scores"]["confident_wrong"]),
        }
        if cat == "unanswerable_schedule":
            by_category[cat]["correct_refusal_count"] = sum(
                1 for r in subset if r["scores"]["correct_refusal"]
            )

    return {
        "total_items": total,
        "retrieval_hit_count": retrieval_hits,
        "retrieval_hit_rate": round(retrieval_hits / total, 4),
        "confident_wrong_count": confident_wrongs,
        "confident_wrong_rate": round(confident_wrongs / total, 4),
        "unanswerable_count": len(unanswerable),
        "correct_refusal_count": correct_refusals,
        "exact_refusal_prefix_count": exact_refusals,
        "correct_refusal_rate": round(correct_refusals / max(1, len(unanswerable)), 4),
        "mean_cost_usd": round(mean_cost_usd, 8),
        "mean_cost_inr": round(mean_cost_inr, 6),
        "total_cost_usd": round(total_cost_usd, 8),
        "total_cost_inr": round(total_cost_inr, 6),
        "mean_latency_sec": round(mean_latency_sec, 4),
        "by_category": by_category,
    }


def render_summary_markdown(
    v1_metrics: Dict[str, Any],
    v2_metrics: Dict[str, Any],
    paired_results: Sequence[Dict[str, Any]],
    model_info: Dict[str, Any],
) -> str:
    """Render eval/results/summary.md."""
    def pct(val: float) -> str:
        return f"{val * 100:.1f}%"

    lines = [
        "# Health Insurance RAG Evaluation Summary",
        "",
        f"- **Generated (UTC):** {model_info['timestamp']}",
        f"- **Chat Model:** `{model_info['chat_model']}`",
        f"- **Embedding Model:** `{model_info['embedding_model']}`",
        f"- **Exchange Rate:** {model_info['usd_to_inr_rate']:.0f} INR / USD",
        f"- **Questions Evaluated:** {v1_metrics['total_items']} per mode",
        "",
        "## Headline Comparison (v1 Baseline vs v2 Improved)",
        "",
        "| Metric | v1 (Baseline) | v2 (Improved) |",
        "| --- | ---: | ---: |",
        (
            f"| Retrieval hit rate (top 5) | "
            f"{pct(v1_metrics['retrieval_hit_rate'])} ({v1_metrics['retrieval_hit_count']}/{v1_metrics['total_items']}) | "
            f"{pct(v2_metrics['retrieval_hit_rate'])} ({v2_metrics['retrieval_hit_count']}/{v2_metrics['total_items']}) |"
        ),
        (
            f"| Confident wrong answers | "
            f"{v1_metrics['confident_wrong_count']} ({pct(v1_metrics['confident_wrong_rate'])}) | "
            f"{v2_metrics['confident_wrong_count']} ({pct(v2_metrics['confident_wrong_rate'])}) |"
        ),
        (
            f"| Correct refusals (unanswerable) | "
            f"{v1_metrics['correct_refusal_count']}/{v1_metrics['unanswerable_count']} ({pct(v1_metrics['correct_refusal_rate'])}) | "
            f"{v2_metrics['correct_refusal_count']}/{v2_metrics['unanswerable_count']} ({pct(v2_metrics['correct_refusal_rate'])}) |"
        ),
        (
            f"| Exact refusal prefix (unanswerable) | "
            f"{v1_metrics['exact_refusal_prefix_count']}/{v1_metrics['unanswerable_count']} | "
            f"{v2_metrics['exact_refusal_prefix_count']}/{v2_metrics['unanswerable_count']} |"
        ),
        (
            f"| Mean cost per query (USD) | "
            f"${v1_metrics['mean_cost_usd']:.6f} | "
            f"${v2_metrics['mean_cost_usd']:.6f} |"
        ),
        (
            f"| Mean cost per query (INR) | "
            f"₹{v1_metrics['mean_cost_inr']:.4f} | "
            f"₹{v2_metrics['mean_cost_inr']:.4f} |"
        ),
        (
            f"| Total eval cost (USD / INR) | "
            f"${v1_metrics['total_cost_usd']:.6f} / ₹{v1_metrics['total_cost_inr']:.4f} | "
            f"${v2_metrics['total_cost_usd']:.6f} / ₹{v2_metrics['total_cost_inr']:.4f} |"
        ),
        (
            f"| Mean latency (seconds) | "
            f"{v1_metrics['mean_latency_sec']:.3f}s | "
            f"{v2_metrics['mean_latency_sec']:.3f}s |"
        ),
        "",
        "## Breakdown by Category",
        "",
        "| Category | Items | v1 Hit Rate | v2 Hit Rate | v1 Confident Wrong | v2 Confident Wrong |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for cat in ("numeric_limit", "coverage_clause", "unanswerable_schedule"):
        v1c = v1_metrics["by_category"].get(cat)
        v2c = v2_metrics["by_category"].get(cat)
        if not v1c or not v2c:
            continue
        lines.append(
            f"| `{cat}` | {v1c['count']} | "
            f"{pct(v1c['retrieval_hit_rate'])} | {pct(v2c['retrieval_hit_rate'])} | "
            f"{v1c['confident_wrong_count']} | {v2c['confident_wrong_count']} |"
        )

    lines.extend(
        [
            "",
            "## Per-Question Results",
            "",
            "| ID | Insurer | Category | Expected Doc | v1 Hit | v2 Hit | v1 CW | v2 CW | v1 Refusal | v2 Refusal |",
            "| --- | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    def b(val: Optional[bool]) -> str:
        if val is None:
            return "-"
        return "Y" if val else "N"

    for row in paired_results:
        item = row["item"]
        s1 = row["v1"]["scores"]
        s2 = row["v2"]["scores"]
        lines.append(
            f"| {item['id']} | {item['insurer']} | `{item['category']}` | "
            f"`{item['expected_doc_type']}` | "
            f"{b(s1['retrieval_hit'])} | {b(s2['retrieval_hit'])} | "
            f"{b(s1['confident_wrong'])} | {b(s2['confident_wrong'])} | "
            f"{b(s1['correct_refusal'])} | {b(s2['correct_refusal'])} |"
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Full traces (answers, retrieved chunks, token counts, costs, latencies, and scoring notes) are stored in `eval/results/eval_log.json`.",
            "- `CW` = `confident_wrong`. `Refusal` applies to `unanswerable_schedule` items (`should_refuse = true`).",
            "- In `v2` mode, `correct_refusal` requires the exact mandated refusal prefix.",
            "",
        ]
    )
    return "\n".join(lines)


def run_evaluation(
    questions_path: Path = EVAL_QUESTIONS_PATH,
    results_dir: Path = EVAL_RESULTS_DIR,
) -> Dict[str, Any]:
    """Run all evaluation items in v1 and v2 mode and persist eval_log.json and summary.md."""
    questions = load_eval_questions(questions_path)
    pipeline = RAGPipeline()

    v1_records: List[Dict[str, Any]] = []
    v2_records: List[Dict[str, Any]] = []
    paired_results: List[Dict[str, Any]] = []

    print(f"Running evaluation on {len(questions)} questions across v1 and v2 modes...")
    for idx, item in enumerate(questions, start=1):
        print(f"  [{idx}/{len(questions)}] {item['id']} ({item['insurer']} / {item['category']})")
        trace_v1 = pipeline.run(query=item["question"], mode="v1")
        scores_v1 = score_item(item, trace_v1, mode="v1")
        rec_v1 = {"item": item, "trace": trace_v1, "scores": scores_v1}
        v1_records.append(rec_v1)

        trace_v2 = pipeline.run(query=item["question"], mode="v2")
        scores_v2 = score_item(item, trace_v2, mode="v2")
        rec_v2 = {"item": item, "trace": trace_v2, "scores": scores_v2}
        v2_records.append(rec_v2)

        paired_results.append(
            {
                "item": item,
                "v1": {"trace": trace_v1, "scores": scores_v1},
                "v2": {"trace": trace_v2, "scores": scores_v2},
            }
        )

    v1_metrics = aggregate_metrics(v1_records)
    v2_metrics = aggregate_metrics(v2_records)
    model_info = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "chat_model": pipeline.settings.chat_model,
        "embedding_model": pipeline.settings.embedding_model,
        "usd_to_inr_rate": pipeline.settings.usd_to_inr,
    }

    log_payload = {
        "metadata": model_info,
        "summary": {
            "v1": v1_metrics,
            "v2": v2_metrics,
        },
        "results": paired_results,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "eval_log.json"
    summary_path = results_dir / "summary.md"

    log_path.write_text(json.dumps(log_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_md = render_summary_markdown(v1_metrics, v2_metrics, paired_results, model_info)
    summary_path.write_text(summary_md, encoding="utf-8")

    print(
        f"\nEvaluation complete:\n"
        f"  Full log : {log_path}\n"
        f"  Summary  : {summary_path}\n"
        f"  v1 hit@5 : {v1_metrics['retrieval_hit_rate'] * 100:.1f}% | "
        f"CW={v1_metrics['confident_wrong_count']} | "
        f"Refusals={v1_metrics['correct_refusal_count']}/{v1_metrics['unanswerable_count']}\n"
        f"  v2 hit@5 : {v2_metrics['retrieval_hit_rate'] * 100:.1f}% | "
        f"CW={v2_metrics['confident_wrong_count']} | "
        f"Refusals={v2_metrics['correct_refusal_count']}/{v2_metrics['unanswerable_count']}"
    )
    return log_payload


def main() -> None:
    try:
        run_evaluation()
    except (FileNotFoundError, ConfigError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
