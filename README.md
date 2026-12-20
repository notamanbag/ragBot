# Indian Health Insurance Policy RAG & Evaluation Suite

A modular, framework-free Python Retrieval-Augmented Generation (RAG) system and evaluation harness for Indian health insurance policy documents covering:

- **Care Health** — Ultimate Care (`wording`, `cis`)
- **Star Health** — Super Star (`wording`, `cis`)
- **HDFC ERGO** — Optima Super Secure (`wording`) and Optima Secure+ (`brochure`)

Built directly with **PyMuPDF (`fitz`)**, **pdfplumber**, **NumPy**, **tiktoken**, **python-dotenv**, and the official **OpenAI** SDK (no LangChain or LlamaIndex).

## Architecture Overview

1. **Ingestion (`src/ingest.py`)**
   - Parses metadata (`insurer`, `plan`, `doc_type`) directly from PDF filenames.
   - Extracts CIS tables with `pdfplumber` and converts them to Markdown rows while excluding overlapping PyMuPDF text blocks to avoid duplicate table text.
   - Extracts prose page by page with PyMuPDF (`fitz`) and records exact 1-indexed `page_number`.
   - Splits content into 500–700 token chunks with 80-token overlap using `tiktoken`, keeping Markdown tables intact whenever possible (and repeating headers if an oversized table must be split by rows).
   - Stores metadata/text in `data/index/chunks.json` and float32 embedding vectors in `data/index/embeddings.npy`.
2. **Retrieval (`src/retriever.py`)**
   - Exact NumPy cosine similarity against `data/index/embeddings.npy`.
   - **`v1` (baseline):** top 5 chunks across all insurers and document types.
   - **`v2` (improved):** classifies query intent (`numeric_limit`, `coverage_clause`, or `customer_specific`), filters by insurer when named, and prioritizes `cis` / `brochure` chunks for `numeric_limit` queries while preserving raw cosine similarity scores.
3. **Generation (`src/generator.py`)**
   - **`v1` (baseline):** standard grounded prompt with no document-type guidance or refusal rule.
   - **`v2` (improved):** enforces `[doc_type, p.<page_number>]` citations and requires the exact refusal prefix when a value depends on the customer's Policy Schedule (`"as specified in the schedule"`, `"as opted"`, or personal policy details):
     > `REFUSAL: This limit depends on the individual customer's Policy Schedule and is not fixed in the public document.`
4. **Pipeline & Telemetry (`src/pipeline.py`)**
   - Tracks embedding, prompt, completion, and total tokens, cost in **USD** and **INR** (at **104 INR/USD** by default), and retrieval/generation/total latency (seconds) for every query.
5. **Evaluation (`src/evaluate.py` + `eval/eval_questions.json`)**
   - Evaluates 20 items (10 `numeric_limit`, 6 `coverage_clause`, 4 `unanswerable_schedule`) in both `v1` and `v2` modes.
   - Scores `retrieval_hit`, `confident_wrong`, and `correct_refusal`.
   - Writes full traces to `eval/results/eval_log.json` and a comparison report to `eval/results/summary.md`.

## Directory Structure

```text
data/
  raw/
    care_ultimate_care_wording.pdf
    care_ultimate_care_cis.pdf
    star_super_star_wording.pdf
    star_super_star_cis.pdf
    hdfc_optima_super_secure_wording.pdf
    hdfc_optima_secure_plus_brochure.pdf
  index/
    chunks.json
    embeddings.npy
eval/
  eval_questions.json
  results/
    eval_log.json
    summary.md
src/
  __init__.py
  config.py
  ingest.py
  retriever.py
  generator.py
  pipeline.py
  evaluate.py
.env.example
requirements.txt
README.md
```

## Setup

1. Create and activate a virtual environment, then install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and set your `OPENAI_API_KEY` (and optional `EMBEDDING_MODEL`, `CHAT_MODEL`, `OPENAI_BASE_URL`, or pricing overrides):
   ```bash
   cp .env.example .env
   ```
3. Place all 6 required policy PDF files inside `data/raw/` using the exact filenames listed above.

## Usage

### 1. Build the local index
```bash
python -m src.ingest
```
To rebuild an existing index from scratch:
```bash
python -m src.ingest --force
```

### 2. Run a query
```bash
python -m src.pipeline --mode v2 --query "What is the waiting period for pre-existing diseases in Care Ultimate Care?"
```
Run baseline `v1` mode or print JSON output:
```bash
python -m src.pipeline --mode v1 --query "What is the grace period under Star Super Star?"
python -m src.pipeline --mode v2 --query "What is my exact deductible on my Care Ultimate Care policy?" --json
```

### 3. Run the evaluation suite
```bash
python -m src.evaluate
```
Results are saved to:
- `eval/results/eval_log.json` (full per-query traces, retrieved chunks, token usage, cost, latency, scoring notes)
- `eval/results/summary.md` (headline `v1` vs `v2` metrics, category breakdown, per-question comparison table)

> **Note:** `eval/eval_questions.json` provides 20 structured items across the three required categories. Because insurer CIS/brochure/wording revisions update specific limits across policy versions, double-check each `expected_answer` against the exact PDF editions you place in `data/raw/` before treating heuristic numeric scoring as final ground truth.

## Error Handling

- Running `python -m src.ingest` stops with a clear error listing every missing PDF in `data/raw/`.
- Running `python -m src.ingest`, `python -m src.pipeline`, or `python -m src.evaluate` stops with a clear message if `OPENAI_API_KEY` is missing or left as a placeholder in `.env`.
- Running `python -m src.pipeline` or `python -m src.evaluate` before indexing stops with a clear message instructing you to run `python -m src.ingest` first.
My health insurance chatbot gave confident, wrong answers.

The model wasn't the problem. I hadn't taught it which document to trust.

As a health insurance PM, I wanted to see how RAG (retrieval-augmented generation) behaves when the same question has different answers depending on the insurer, the policy, and the customer. So I built one from scratch on public policy wordings, Customer Information Sheets (CIS), and brochures from Care Health, Star Health, and HDFC ERGO.

What broke it:

Policy wordings often say "as specified in the Policy Schedule" without giving the actual limit. That number sits in a customer-specific schedule the bot never sees. My v1 found the clause, couldn't find the number, and answered anyway. It even used a Star Health limit to answer a Care Health question.

v2 fixed this with three changes:
→ Tagged every chunk by document type, insurer, and plan
→ Classified each query's intent to pick the right source
→ Added a refusal path for customer-specific questions, with page citations

On my 20-question test set: retrieval hit rate 60% → 95%, confident wrong answers 4 → 1, correct refusals 25% → 100%. (Small sample, so directional only. Full breakdown in the image.)

It wasn't perfect. My hard priority sorting pushed a relevant HDFC ERGO chunk out of the top 5 and broke a question v1 had answered correctly. Next: a soft relevance boost with fallback retrieval.

In insurance, "I can't answer this" is a feature. A confident wrong answer is the bug.

If you've built RAG in a regulated domain, how do you handle questions the documents can't answer?

Personal project on public documents. Views are my own.

#RAG #AIProductManagement #HealthInsurance