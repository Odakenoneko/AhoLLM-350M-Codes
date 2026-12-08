#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 2GPU・DDP強制の比較ベンチ（LitGPT既定はFSDP(HYBRID_SHARD)）
set -uo pipefail
PY="$HOME/venvs/ja350m/bin/python"
S="$ROOT/scripts/run_pilot.py"
echo '######## BENCH 2GPU-DDP: compile ON, devices=2, micro4/global64 ########'
FORCE_DDP=1 $PY "$S" --tokens 2000000 --tag bench_2gpu_ddp --devices 2 --micro 4 --global-batch 64
echo '######## BENCH 2GPU-DDP DONE ########'
