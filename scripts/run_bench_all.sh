#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Day 2 効率ベンチ: 2M tokens × 2条件を順番に実行
set -uo pipefail
PY="$HOME/venvs/ja350m/bin/python"
S="$ROOT/scripts/run_pilot.py"

echo '######## BENCH A: torch.compile ON, micro4/global64 ########'
ENABLE_COMPILE=1 $PY "$S" --tokens 2000000 --tag bench_compile --micro 4 --global-batch 64
echo '######## BENCH B: compile OFF, micro8/global128 ########'
$PY "$S" --tokens 2000000 --tag bench_m8g128 --micro 8 --global-batch 128
echo '######## BENCH ALL DONE ########'
