#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 本番SFT: magpie 132k（43.6M tokens）・1エポック・実効バッチ32・lr2e-5
set -uo pipefail
PY="$HOME/venvs/ja350m/bin/python"
S="$ROOT/scripts/run_sft.py"
echo '######## SFT MAIN START ########'
CUDA_VISIBLE_DEVICES=0 $PY "$S" --data sft_main --tag sft_main --epochs 1 \
  --lr 2e-5 --micro 8 --accum 4
echo '######## SFT MAIN DONE ########'
