#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 組み合わせ確認: reduce-overhead + micro8/global64（250W・2GPU・2M tokens）
set -uo pipefail
PY="$HOME/venvs/ja350m/bin/python"
S="$ROOT/scripts/run_pilot.py"
echo '######## BENCH E: reduce-overhead + micro8/global64 ########'
COMPILE_MODE=reduce-overhead $PY "$S" --tokens 2000000 --tag eff_combo --devices 2 --micro 8 --global-batch 64
echo '######## BENCH E DONE ########'
