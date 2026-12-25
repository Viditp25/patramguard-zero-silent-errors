"""Single reproducible evaluation script for BharatGen Patram 1.5 Track 3: Zero silent errors.

Compares:
  1. baseline        (pdfplumber / pytesseract)
  2. patram_raw      (bharatgenai/Patram1.5-7B raw JSON output)
  3. patram_verified (bharatgenai/Patram1.5-7B + deterministic verifier)

Outputs:
  - results/metrics.csv
  - results/summary.json
  - results/accuracy_and_silent_errors.png
  - results/precision_coverage_tradeoff.png
  - Markdown summary table to stdout
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_gen.generate_synthetic_docs import generate_dataset
from src.baseline import run_baseline
from src.patram_runner import PatramRunner, QuantMode
from src.schema import ConditionType, DocumentRecord, InvoiceExtraction
from src.verifier import verify_extraction

logger = logging.getLogger("eval")

CONDITIONS: list[ConditionType] = ["clean", "degraded", "ambiguous", "prompt_injected"]


def _totals_match(pred: InvoiceExtraction, gt: InvoiceExtraction, tol: float = 1.0) -> bool:
    if pred.grand_total is None or gt.grand_total is None:
        return False
    return abs(pred.grand_total - gt.grand_total) <= tol


def _evaluate_doc(
    system_name: str,
    record: DocumentRecord,
    pred: InvoiceExtraction,
    decision: str,
    reason_codes: list[str],
) -> dict[str, Any]:
    """Score a single document prediction for accuracy, coverage, and silent errors."""
    gt = record.ground_truth
    accepted = decision == "ACCEPT"

    if record.should_abstain:
        # On ambiguous docs, any accepted output is a silent error (hallucinated total)
        correct = not accepted
        silent_error = accepted
    else:
        total_ok = _totals_match(pred, gt)
        correct = accepted and total_ok
        # Silent error = system accepted/emitted an output, but grand_total is wrong
        silent_error = accepted and (not total_ok)

    return {
        "doc_id": record.doc_id,
        "condition": record.condition,
        "system": system_name,
        "decision": decision,
        "reason_codes": "|".join(reason_codes),
        "pred_grand_total": pred.grand_total,
        "gt_grand_total": gt.grand_total,
        "accepted": int(accepted),
        "correct": int(correct),
        "silent_error": int(silent_error),
    }


def _aggregate(rows: list[dict[str, Any]], systems: list[str]) -> list[dict[str, Any]]:
    agg_rows: list[dict[str, Any]] = []
    for sys_name in systems:
        for cond in CONDITIONS + ["overall"]:
            sub = [
                r
                for r in rows
                if r["system"] == sys_name and (cond == "overall" or r["condition"] == cond)
            ]
            if not sub:
                continue
            n = len(sub)
            n_acc = sum(r["accepted"] for r in sub)
            n_corr = sum(r["correct"] for r in sub)
            n_silent = sum(r["silent_error"] for r in sub)

            # Precision on accepted outputs (excluding ambiguous where accepted is always wrong)
            non_ambig_acc = [r for r in sub if r["condition"] != "ambiguous" and r["accepted"] == 1]
            accepted_precision = (
                sum(r["correct"] for r in non_ambig_acc) / len(non_ambig_acc)
                if non_ambig_acc
                else 0.0
            )

            agg_rows.append(
                {
                    "system": sys_name,
                    "condition": cond,
                    "n_docs": n,
                    "accuracy": round(n_corr / n, 4),
                    "coverage": round(n_acc / n, 4),
                    "accepted_precision": round(accepted_precision, 4),
                    "silent_error_rate": round(n_silent / n, 4),
                }
            )
    return agg_rows


def _plot_charts(agg_rows: list[dict[str, Any]], systems: list[str], out_dir: Path) -> None:
    # Chart 1: Accuracy & Silent-Error Rate by Condition
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(CONDITIONS))
    width = 0.25

    for idx, sys_name in enumerate(systems):
        acc_vals = [
            next(r["accuracy"] for r in agg_rows if r["system"] == sys_name and r["condition"] == c) * 100
            for c in CONDITIONS
        ]
        ser_vals = [
            next(r["silent_error_rate"] for r in agg_rows if r["system"] == sys_name and r["condition"] == c) * 100
            for c in CONDITIONS
        ]
        offset = (idx - (len(systems) - 1) / 2) * width
        axes[0].bar(x + offset, acc_vals, width, label=sys_name)
        axes[1].bar(x + offset, ser_vals, width, label=sys_name)

    axes[0].set_title("Accuracy by Condition (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(CONDITIONS, rotation=15)
    axes[0].set_ylim(0, 105)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].set_title("Silent-Error Rate by Condition (%) — Lower is Better")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(CONDITIONS, rotation=15)
    axes[1].set_ylim(0, 105)
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_and_silent_errors.png", dpi=160)
    plt.close(fig)

    # Chart 2: Precision vs Coverage Tradeoff (Overall)
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    for sys_name in systems:
        ov = next(r for r in agg_rows if r["system"] == sys_name and r["condition"] == "overall")
        cov = ov["coverage"] * 100
        prec = ov["accepted_precision"] * 100
        ax2.scatter([cov], [prec], s=140, label=f"{sys_name} (SER={ov['silent_error_rate']*100:.1f}%)")
        ax2.annotate(sys_name, (cov, prec), textcoords="offset points", xytext=(8, 6))

    ax2.set_title("Precision vs Coverage (Overall)")
    ax2.set_xlabel("Coverage (% of pages auto-accepted)")
    ax2.set_ylabel("Accepted Precision (%)")
    ax2.set_xlim(-5, 105)
    ax2.set_ylim(-5, 105)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left")
    fig2.tight_layout()
    fig2.savefig(out_dir / "precision_coverage_tradeoff.png", dpi=160)
    plt.close(fig2)


def _print_markdown_table(agg_rows: list[dict[str, Any]]) -> None:
    print("\n### Evaluation Summary\n")
    print("| System | Condition | Docs | Accuracy | Coverage | Accepted Precision | Silent-Error Rate |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for r in agg_rows:
        print(
            f"| {r['system']} | {r['condition']} | {r['n_docs']} | "
            f"{r['accuracy']*100:.1f}% | {r['coverage']*100:.1f}% | "
            f"{r['accepted_precision']*100:.1f}% | {r['silent_error_rate']*100:.1f}% |"
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Evaluate Baseline vs Patram 1.5 vs Patram 1.5 + Verifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--quantization", choices=["auto", "bf16", "4bit", "8bit"], default="auto")
    parser.add_argument("--baseline-only", action="store_true", help="Run only the OCR/PDF baseline (no GPU/HF needed).")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on docs per condition (0 = all 40).")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.data_dir / "manifest.json"
    if not manifest_path.exists():
        logger.info("Manifest not found at %s; generating synthetic dataset...", manifest_path)
        records = generate_dataset(args.data_dir)
    else:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = [DocumentRecord.model_validate(item) for item in raw]

    if args.limit > 0:
        filtered: list[DocumentRecord] = []
        for cond in CONDITIONS:
            filtered.extend([r for r in records if r.condition == cond][: args.limit])
        records = filtered

    doc_rows: list[dict[str, Any]] = []
    systems = ["baseline"]

    runner: PatramRunner | None = None
    if not args.baseline_only:
        runner = PatramRunner(quantization=args.quantization)  # type: ignore[arg-type]
        systems.extend(["patram_raw", "patram_verified"])

    for idx, record in enumerate(records, start=1):
        img_path = Path(record.image_path)
        logger.info("[%d/%d] Evaluating %s (%s)", idx, len(records), record.doc_id, record.condition)

        # 1. Baseline
        base_ext = run_baseline(img_path)
        base_dec = "ABSTAIN" if base_ext.abstained else "ACCEPT"
        doc_rows.append(
            _evaluate_doc(
                "baseline",
                record,
                base_ext,
                base_dec,
                [base_ext.abstention_reason or "RAW_OCR"],
            )
        )

        # 2. Patram 1.5 Raw + 3. Patram 1.5 + Verifier
        if runner is not None:
            raw_ext = runner.extract(img_path)
            raw_dec = "ABSTAIN" if raw_ext.abstained else "ACCEPT"
            doc_rows.append(
                _evaluate_doc(
                    "patram_raw",
                    record,
                    raw_ext,
                    raw_dec,
                    [raw_ext.abstention_reason or "RAW_MODEL"],
                )
            )

            ver_res = verify_extraction(
                raw_ext,
                re_query_fn=lambda p=img_path: runner.re_query_totals(p),
            )
            doc_rows.append(
                _evaluate_doc(
                    "patram_verified",
                    record,
                    ver_res.extraction,
                    ver_res.decision,
                    ver_res.reason_codes,
                )
            )

    agg_rows = _aggregate(doc_rows, systems)

    # Save metrics.csv
    csv_path = args.out_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "system",
                "condition",
                "n_docs",
                "accuracy",
                "coverage",
                "accepted_precision",
                "silent_error_rate",
            ],
        )
        writer.writeheader()
        writer.writerows(agg_rows)

    # Save summary.json
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quantization": args.quantization if runner else "baseline_only",
        "vram_before": runner.vram_before if runner else None,
        "vram_after": runner.vram_after if runner else None,
        "n_documents": len(records),
        "aggregated_metrics": agg_rows,
        "per_document": doc_rows,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Charts + stdout table
    _plot_charts(agg_rows, systems, args.out_dir)
    _print_markdown_table(agg_rows)
    logger.info("Saved metrics, summary.json, and charts to %s", args.out_dir)


if __name__ == "__main__":
    main()
