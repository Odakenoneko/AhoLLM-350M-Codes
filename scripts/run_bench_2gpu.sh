#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 2GPU復活後のスループット確認: compile ON・2 devices・micro4/global64・2M tokens
set -uo pipefail
PY="$HOME/venvs/ja350m/bin/python"
S="$ROOT/scripts/run_pilot.py"
echo '######## BENCH 2GPU: compile ON, devices=2, micro4/global64 ########'
$PY "$S" --tokens 2000000 --tag bench_2gpu --devices 2 --micro 4 --global-batch 64
echo '######## BENCH 2GPU DONE ########'
