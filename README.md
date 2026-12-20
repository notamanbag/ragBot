# Indian Health Insurance Policy RAG & Evaluation Suite

A modular, framework-free Python Retrieval-Augmented Generation (RAG) system and evaluation harness for Indian health insurance policy documents covering:

- **Care Health** — Ultimate Care (`wording`, `cis`)
- **Star Health** — Super Star (`wording`, `cis`)
- **HDFC ERGO** — Optima Super Secure (`wording`) and Optima Secure+ (`brochure`)

Built directly with **PyMuPDF (`fitz`)**, **pdfplumber**, **NumPy**, **tiktoken**, **python-dotenv**, and the official **OpenAI** SDK (no LangChain or LlamaIndex).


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
