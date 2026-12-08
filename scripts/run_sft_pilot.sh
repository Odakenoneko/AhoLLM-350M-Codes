#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 10kパイロットSFT: 1エポック・実効バッチ32(8×4)・lr2e-5・アシスタントのみloss
set -uo pipefail
PY="$HOME/venvs/ja350m/bin/python"
S="$ROOT/scripts/run_sft.py"
echo '######## SFT PILOT START ########'
CUDA_VISIBLE_DEVICES=0 $PY "$S" --data sft_pilot --tag sft_pilot --epochs 1 \
  --lr 2e-5 --micro 8 --accum 4
echo '######## SFT PILOT DONE ########'
