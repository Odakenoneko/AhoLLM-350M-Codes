#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 効率化ベンチ（Day 1以降・250W制限下・同一2M tokens・2GPU FSDP）
# A: 現行 baseline / B: micro8 / C: compile reduce-overhead / D: compile max-autotune
set -uo pipefail
PY="$HOME/venvs/ja350m/bin/python"
S="$ROOT/scripts/run_pilot.py"

echo '######## BENCH A: baseline compile(default) micro4/global64 ########'
$PY "$S" --tokens 2000000 --tag eff_baseline --devices 2 --micro 4 --global-batch 64
echo '######## BENCH B: micro8/global64 ########'
$PY "$S" --tokens 2000000 --tag eff_micro8 --devices 2 --micro 8 --global-batch 64
echo '######## BENCH C: compile reduce-overhead ########'
COMPILE_MODE=reduce-overhead $PY "$S" --tokens 2000000 --tag eff_reduce --devices 2 --micro 4 --global-batch 64
echo '######## BENCH D: compile max-autotune ########'
COMPILE_MODE=max-autotune $PY "$S" --tokens 2000000 --tag eff_maxtune --devices 2 --micro 4 --global-batch 64
echo '######## EFF BENCH ALL DONE ########'
