#!/usr/bin/env bash
# Project checks for `gpu-check` (ml-infra `remote.check`), run from the repo root: one tiny
# training epoch on the GPU. It fails if no gradient reaches the network (the PyTorch clamp
# issue, risk_aware/README.md), and prints the patch notice when the fix is active.
set -euo pipefail
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
python3 risk_aware/train.py --device cuda --limit 4 --epochs 1 --batch-size 4 --out-dir "$tmp" 2>&1 \
  | grep -E "^(Training on|epoch|Newer PyTorch)" || { echo "training smoke test failed"; exit 1; }
echo "risk-aware training: ok"
