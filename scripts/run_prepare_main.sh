#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -uo pipefail
PY="$HOME/venvs/ja350m/bin/python"
S="$ROOT/scripts/prepare_main_data.py"
$PY "$S"
echo 'PREP_MAIN_SCRIPT_DONE'
