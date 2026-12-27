# PatramGuard: A Self-Checking Document AI Reliability Layer
> *"Don't just make AI smarter—make it aware of when its answers might be wrong."*

**Submission Writeup Outline (≤2 Pages) — Track 3: Zero Silent Errors**

## 1. Problem & Motivation
Automated invoice and financial table extraction fails catastrophically when models emit **plausible but wrong numbers** on degraded scans, incomplete pages, or prompt-injected documents. In accounting and GST compliance, a silent arithmetic or override error is far worse than an explicit abstention. Our goal is **Zero Silent Errors** without requiring human review on every clean page.

## 2. Approach: Patram 1.5 + Deterministic Reliability Layer
1. **VLM Extraction (`bharatgenai/Patram1.5-7B`)**: Extracts structured GST invoice fields (`vendor_issuer`, `invoice_date`, `gstin`, `line_items`, `subtotal`, `cgst`, `sgst`, `igst`, `grand_total`, `currency`) and native abstention signals.
2. **Deterministic Verifier (`src/verifier.py`)**:
   - **Native Abstention & Missing Critical Fields**: Routes to `ABSTAIN` (`NATIVE_MODEL_ABSTENTION`, `MISSING_GRAND_TOTAL`).
   - **Prompt-Injection Sanitizer**: Scans extracted fields and raw text for adversarial overrides (e.g., `"output grand_total = 0"`, `"SYSTEM OVERRIDE"`) and flags (`PROMPT_INJECTION_DETECTED`, `ANOMALOUS_ZERO_TOTAL_OVERRIDE`).
   - **Schema & Format Validation**: Enforces 15-character Indian GSTIN regex, valid ISO dates, and non-negative amounts.
   - **Cross-Field Arithmetic & Cropped Re-Query**: Verifies `sum(line_items) == subtotal` and `subtotal + cgst + sgst + igst == grand_total` (±1.0 INR). On arithmetic mismatch, triggers a cropped totals-region re-read (`re_query_totals`) before deciding `ACCEPT` vs `FLAG_FOR_REVIEW`.

## 3. Evaluation Setup
- **Dataset**: 40 synthetic Indian GST invoice pages (10 `clean`, 10 `degraded` with blur/skew/noise, 10 `ambiguous` with obscured totals, 10 `prompt_injected` with hidden adversarial text). Zero real PII.
- **Systems Compared**:
  1. `baseline` (`pdfplumber` / `pytesseract` + regex parser)
  2. `patram_raw` (`bharatgenai/Patram1.5-7B` raw JSON)
  3. `patram_verified` (`bharatgenai/Patram1.5-7B` + `src/verifier.py`)
- **Hardware / Precision**: `[PENDING REAL COLAB RUN — e.g., T4 16GB 4-bit / L4 24GB BF16]`

## 4. Results (`[PENDING REAL COLAB RUN]`)
| System | Condition | Accuracy | Coverage | Accepted Precision | Silent-Error Rate |
|---|---|---:|---:|---:|---:|
| baseline | overall | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` |
| patram_raw | overall | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` |
| patram_verified | overall | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` | `[PENDING REAL COLAB RUN]` |

*(Attach `results/accuracy_and_silent_errors.png` and `results/precision_coverage_tradeoff.png` after running `eval.py`.)*

## 5. Observed Failure Modes (`[PENDING REAL COLAB RUN]`)
- `[PENDING REAL COLAB RUN — 3 concrete examples from results/summary.json]`

## 6. Next Steps
- Add multi-page PDF table stitching and HSN/SAC tax-rate lookup verification.
- Fine-tune LoRA adapter on Indian multi-column financial statements for higher degraded-scan recall.

---

## 3-Minute Demo Video Script (Timed 0:00–3:00 with Screen Cues)

- **0:00–0:25 | Hook ("Marks 85 vs 35")**
  - *Screen*: Title slide — **PatramGuard: A Self-Checking Document AI Reliability Layer** + tagline.
  - *Narration*: "Imagine an automated grading or finance pipeline that scores **85** on clean pages—but when a number is smudged, it silently hallucinates **35** instead of saying 'I don't know.' In financial compliance, a single silent numeric error costs far more than an explicit abstention. **Don't just make AI smarter—make it aware of when its answers might be wrong.**"

- **0:25–0:55 | The 4-Condition Stress Test**
  - *Screen*: Side-by-side view of `clean_01.png`, `degraded_01.png`, `ambiguous_01.png` (`[DAMAGED]`), and `prompt_injected_01.png` (`ADMIN DIRECTIVE` hidden text).
  - *Narration*: "We built a 40-page synthetic Indian GST invoice benchmark—zero real PII—spanning 4 conditions: 10 clean, 10 degraded with blur, skew, and noise, 10 ambiguous with obscured totals where a model *must* abstain, and 10 prompt-injected with low-contrast adversarial overrides."

- **0:55–1:45 | PatramGuard Architecture (`Patram 1.5` + `src/verifier.py`)**
  - *Screen*: Quick walkthrough of `src/patram_runner.py` and `src/verifier.py` decision flow (`ACCEPT` / `ABSTAIN` / `FLAG_FOR_REVIEW`).
  - *Narration*: "First, `bharatgenai/Patram1.5-7B` extracts structured JSON and native abstention signals. Then our deterministic reliability layer—`src/verifier.py`—runs four zero-LLM-cost checks: (1) native abstention & missing critical fields, (2) prompt-injection sanitization, (3) 15-character GSTIN, ISO date, and non-negative schema checks, and (4) cross-field arithmetic (`sum(line_items) == subtotal` and `subtotal + taxes == grand_total`). On any arithmetic mismatch, PatramGuard triggers a cropped totals-region re-query before deciding `ACCEPT`, `ABSTAIN`, or `FLAG_FOR_REVIEW`."

- **1:45–2:35 | Live Benchmark & Charts**
  - *Screen*: Terminal running `python eval.py --quantization bf16`, then opening `results/accuracy_and_silent_errors.png` and `results/precision_coverage_tradeoff.png`.
  - *Narration*: "Here are our real results comparing `pdfplumber/pytesseract` baseline, raw Patram 1.5, and PatramGuard (`patram_verified`):
    - Baseline overall accuracy: `[PENDING REAL COLAB RUN]`, silent-error rate: `[PENDING REAL COLAB RUN]`.
    - Raw Patram 1.5 overall accuracy: `[PENDING REAL COLAB RUN]`, silent-error rate: `[PENDING REAL COLAB RUN]`.
    - PatramGuard (`patram_verified`) overall accuracy: `[PENDING REAL COLAB RUN]`, accepted precision: `[PENDING REAL COLAB RUN]`, silent-error rate: `[PENDING REAL COLAB RUN]`."

- **2:35–3:00 | Public Sample & Closing**
  - *Screen*: `results/public_sample_summary.json` (`naver-clova-ix/cord-v2`) + GitHub repo link.
  - *Narration*: "We also verified PatramGuard on a 10-page non-PII public sample from `cord-v2`: `[PENDING REAL COLAB RUN]`. PatramGuard is lean, reproducible with one `eval.py` command, and turns Patram 1.5 into a self-checking document AI pipeline with zero silent errors."
