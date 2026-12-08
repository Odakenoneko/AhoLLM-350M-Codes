#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Day-0 本パイロット: 10M tokens / lr=1e-3 / 1GPU
set -uo pipefail
export PATH="$HOME/venvs/ja350m/bin:$PATH"
python "$ROOT/scripts/run_pilot.py" --tokens 10000000 --tag pilot_10m_v2 --lr 0.001
