#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -uo pipefail
PY="$HOME/venvs/ja350m/bin/python"
S="$ROOT/scripts/run_pilot.py"
echo '######## BENCH C: compile ON, micro8/global128 ########'
ENABLE_COMPILE=1 $PY "$S" --tokens 2000000 --tag bench_combo --micro 8 --global-batch 128
echo '######## BENCH C DONE ########'
