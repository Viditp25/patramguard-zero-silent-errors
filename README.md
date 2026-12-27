# PatramGuard: A Self-Checking Document AI Reliability Layer

> *"Don't just make AI smarter—make it aware of when its answers might be wrong."*

Reproducible extraction, verification, and evaluation pipeline for **Indian GST invoices and financial summary tables** using **`bharatgenai/Patram1.5-7B`** (SigLIP2 + OLMo-3-7B-Instruct) for BharatGen Patram Innovision Hackathon 2026 — Track 3: **Zero Silent Errors**.

## Problem Statement
In automated financial document processing, **silent numeric errors** (e.g., hallucinated totals on damaged pages, OCR digit swaps, or adversarial prompt-injection overrides) are far costlier than explicit abstentions. We pair **Patram 1.5** (`bharatgenai/Patram1.5-7B`) with a deterministic **Zero-Silent-Errors Verifier** (`src/verifier.py`) that enforces cross-field arithmetic consistency, GSTIN/date schema validity, prompt-injection sanitization, and cropped re-query agreement—routing uncertain or tampered pages to `ABSTAIN` or `FLAG_FOR_REVIEW` instead of silently emitting wrong numbers.

## Repository Structure
- `data_gen/generate_synthetic_docs.py` — Generates 40 synthetic Indian GST invoice page images + ground-truth JSON across 4 conditions (`clean`, `degraded`, `ambiguous`, `prompt_injected`). Zero real PII.
- `src/schema.py` — Canonical Pydantic schema (`InvoiceExtraction`, `VerificationResult`) and prompt template.
- `src/baseline.py` — `pdfplumber` / `pytesseract` baseline extractor.
- `src/patram_runner.py` — `bharatgenai/Patram1.5-7B` loader (`trust_remote_code=True`) with `bf16` / `4bit` / `8bit` CLI flags, VRAM logging, native abstention capture, and cropped totals re-query.
- `src/verifier.py` — Deterministic reliability layer returning `ACCEPT`, `ABSTAIN`, or `FLAG_FOR_REVIEW` with exact reason codes.
- `eval.py` — Single reproducible benchmark script saving `results/metrics.csv`, `results/summary.json`, and 2 charts in `results/`.
- `docs/writeup_outline.md` — ≤2-page submission outline + ≤2-minute demo script.
- `scripts/run_bf16_cloud.sh` — One-shot script for 24 GB+ GPUs (Colab L4 / A100).
- `scripts/eval_public_sample.py` — Optional runner for a tiny public non-PII sample (`naver-clova-ix/cord-v2` or `nielsr/funsd`) using the same Patram 1.5 + Verifier pipeline.

## Setup & GPU Notes
1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: `pytesseract` also requires the system `tesseract` binary; on Ubuntu: `sudo apt-get install -y tesseract-ocr`.)*
2. **Authenticate with Hugging Face** (`bharatgenai/Patram1.5-7B` is a gated repo):
   ```bash
   export HF_TOKEN=hf_your_token_here   # PowerShell: $env:HF_TOKEN="hf_your_token_here"
   ```
3. **Hardware & Quantization**:
   - **Full BF16 (Recommended for final submission)**: Requires **20–24 GB+ VRAM** (e.g., NVIDIA L4 24 GB or A100 40/80 GB). Run `bash scripts/run_bf16_cloud.sh` or `python eval.py --quantization bf16`.
   - **Local 8 GB GPU fallback (e.g., RTX 5050 8 GB)**: `--quantization auto` automatically selects **4-bit NF4** (`bitsandbytes`) when VRAM < 20 GB. Requires `bitsandbytes` installed (`pip install bitsandbytes`).

## Reproducible Single-Command Evaluation
```bash
python eval.py
```
Outputs:
- `results/metrics.csv`
- `results/summary.json`
- `results/accuracy_and_silent_errors.png`
- `results/precision_coverage_tradeoff.png`

## Results (`[PENDING REAL COLAB RUN]`)
*(Note: Local `results/baseline_summary.json` recorded 25.0% overall accuracy / 0.0% coverage / 0.0% silent-error rate across 40 docs because the local `tesseract` binary was absent; full Tesseract + Patram 1.5 4-bit T4 Colab run is pending.)*

| System | Condition | Docs | Accuracy | Coverage | Accepted Precision | Silent-Error Rate |
|---|---|---:|---:|---:|---:|---:|
| baseline (Tesseract OCR) | overall | 40 | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` |
| patram_raw (Patram 1.5 4-bit T4) | overall | 40 | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` |
| patram_verified (Patram 1.5 + PatramGuard) | overall | 40 | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` |

## Concrete Failure Cases (`[PENDING REAL COLAB RUN]`)
1. **Failure Case 1**: `[PENDING REAL COLAB RUN]`
2. **Failure Case 2**: `[PENDING REAL COLAB RUN]`
3. **Failure Case 3**: `[PENDING REAL COLAB RUN]`
