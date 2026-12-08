#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# プロキシLRスキャン 2点目: lr=2e-3 / 10M tokens / 1GPU
set -uo pipefail
export PATH="$HOME/venvs/ja350m/bin:$PATH"
python "$ROOT/scripts/run_pilot.py" --tokens 10000000 --tag pilot_lr2e3 --lr 0.002
