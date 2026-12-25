#!/usr/bin/env bash
set -euo pipefail

# Run full BF16 evaluation on a 24 GB+ GPU (e.g., Google Colab L4 / A100)
# Usage:
#   export HF_TOKEN="hf_..."
#   bash scripts/run_bf16_cloud.sh

if [ -z "${HF_TOKEN:-}" ]; then
  echo "ERROR: HF_TOKEN is not set. bharatgenai/Patram1.5-7B is a gated repo."
  exit 1
fi

if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -qq && sudo apt-get install -y -qq tesseract-ocr || apt-get install -y -qq tesseract-ocr
fi

python -m pip install -q -r requirements.txt
python data_gen/generate_synthetic_docs.py --out-dir data/synthetic --seed 2026
python eval.py --quantization bf16 --data-dir data/synthetic --out-dir results
