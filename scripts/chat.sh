#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# PowerShellから: wsl.exe -- bash "$ROOT/scripts/chat.sh" [tag]
set -uo pipefail
exec "$HOME/venvs/ja350m/bin/python" \
  "$ROOT/scripts/chat_interactive.py" "${1:-sft_main}"
