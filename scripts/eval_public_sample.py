"""Optional public benchmark sample runner for PatramGuard (non-PII public datasets).

Supports running the exact same Patram 1.5 + Verifier pipeline on a tiny sample
(10-20 pages) from Hugging Face public datasets such as:
  - naver-clova-ix/cord-v2 (receipts, non-PII)
  - nielsr/funsd (scanned forms, non-PII)

Requires: pip install datasets
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.patram_runner import PatramRunner
from src.verifier import verify_extraction

logger = logging.getLogger("eval_public_sample")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run PatramGuard on a tiny public Hugging Face sample.")
    parser.add_argument("--dataset", default="naver-clova-ix/cord-v2", help="HF dataset ID (e.g., naver-clova-ix/cord-v2 or nielsr/funsd)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=10, help="Number of public pages to evaluate (default: 10)")
    parser.add_argument("--quantization", choices=["auto", "bf16", "4bit", "8bit"], default="auto")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("The 'datasets' package is required. Install it with: pip install datasets")
        sys.exit(1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_img_dir = args.out_dir / "public_sample_images"
    tmp_img_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading %d samples from %s (%s)...", args.limit, args.dataset, args.split)
    ds = load_dataset(args.dataset, split=f"{args.split}[:{args.limit}]")

    runner = PatramRunner(quantization=args.quantization)  # type: ignore[arg-type]
    rows: list[dict[str, Any]] = []

    for idx, item in enumerate(ds):
        img = item["image"].convert("RGB")
        img_path = tmp_img_dir / f"public_{idx:02d}.png"
        img.save(img_path, format="PNG")

        raw_ext = runner.extract(img_path)
        ver_res = verify_extraction(
            raw_ext,
            re_query_fn=lambda p=img_path: runner.re_query_totals(p),
        )
        rows.append(
            {
                "sample_id": f"public_{idx:02d}",
                "raw_abstained": raw_ext.abstained,
                "raw_grand_total": raw_ext.grand_total,
                "verified_decision": ver_res.decision,
                "reason_codes": ver_res.reason_codes,
                "re_queried": ver_res.re_queried,
            }
        )

    out_path = args.out_dir / "public_sample_summary.json"
    out_path.write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "split": args.split,
                "n_samples": len(rows),
                "quantization": args.quantization,
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    counts = {
        d: sum(1 for r in rows if r["verified_decision"] == d)
        for d in ("ACCEPT", "ABSTAIN", "FLAG_FOR_REVIEW")
    }
    print(f"\n### Public Sample Summary ({args.dataset}, n={len(rows)})")
    print(f"ACCEPT: {counts['ACCEPT']} | ABSTAIN: {counts['ABSTAIN']} | FLAG_FOR_REVIEW: {counts['FLAG_FOR_REVIEW']}")
    print(f"Saved details to {out_path}")


if __name__ == "__main__":
    main()
