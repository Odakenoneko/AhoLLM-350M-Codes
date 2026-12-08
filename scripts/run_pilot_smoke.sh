#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -uo pipefail
export PATH="$HOME/venvs/ja350m/bin:$PATH"
python "$ROOT/scripts/run_pilot.py" --tokens 100000 --tag pilot_smoke
