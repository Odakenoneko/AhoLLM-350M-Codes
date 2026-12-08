#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Day 1 続き: DataTrove MinHash重複排除（全6.5GBコーパス）
set -uo pipefail
PY="$HOME/venvs/ja350m/bin/python"
P="$ROOT"
echo '######## DATATROVE FULL START ########'
$PY "$P/scripts/prepare_dedup_input.py"
$PY "$P/scripts/run_datatrove_dedup.py"
echo '######## DATATROVE FULL DONE ########'
