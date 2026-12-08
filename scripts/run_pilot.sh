#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Day-0 パイロット起動（引数は $1 で python に渡す）
set -uo pipefail
export PATH="$HOME/venvs/ja350m/bin:$PATH"
python "$ROOT/scripts/run_pilot.py" "$@"
