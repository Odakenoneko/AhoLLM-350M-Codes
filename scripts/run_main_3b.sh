#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 本走: T2確定（8h判定で採用）・3B tokens・2GPU FSDP・peak LR 2e-3・WSD・micro8・ckpt100steps
set -uo pipefail
PY="$HOME/venvs/ja350m/bin/python"
S="$ROOT/scripts/run_main.py"
echo '######## MAIN 3B T2 START ########'
# micro8で約7%高速化（同一global64＝実効バッチ不変）、--resumeはckptが無ければstep0から開始
$PY "$S" --tokens 3000000000 --devices 2 --tag main_3b_t2 --micro 8 --resume
echo '######## MAIN 3B T2 DONE ########'
