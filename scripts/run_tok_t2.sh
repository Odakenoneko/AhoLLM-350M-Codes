#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# T2(raw) 8h判定ラン — GPU1
set -uo pipefail
PY="$HOME/venvs/ja350m/bin/python"
S="$ROOT/scripts/run_tok_compare.py"
echo '######## TOK T2 START ########'
CUDA_VISIBLE_DEVICES=1 $PY "$S" --tok t2 --tokens 500000000 --tag tok_t2_500m --resume
echo '######## TOK T2 DONE ########'
