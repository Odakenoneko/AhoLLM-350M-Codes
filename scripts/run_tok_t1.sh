#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# T1(MeCab) 8h判定ラン — GPU0
set -uo pipefail
PY="$HOME/venvs/ja350m/bin/python"
S="$ROOT/scripts/run_tok_compare.py"
echo '######## TOK T1 START ########'
CUDA_VISIBLE_DEVICES=0 $PY "$S" --tok t1 --tokens 500000000 --tag tok_t1_500m --resume
echo '######## TOK T1 DONE ########'
