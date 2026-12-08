#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 01_download_data.sh をWSLからdetached起動するランチャー
# 使い方: wsl.exe -- bash -lc "tr -d '\r' < "$ROOT/scripts/launch_download.sh" > /tmp/launch_dl.sh; bash /tmp/launch_dl.sh"
set -uo pipefail

PROJ="$ROOT"
[ -f "$PROJ/scripts/01_download_data.sh" ] || { echo "script not found"; exit 1; }

tr -d '\r' < "$PROJ/scripts/01_download_data.sh" > /tmp/dl350.sh
export PATH="$HOME/venvs/ja350m/bin:$PATH"

# setsid で制御端末・プロセスグループから切り離して生存させる
setsid nohup bash /tmp/dl350.sh all > "$PROJ/logs/download.log" 2>&1 < /dev/null &

sleep 3
if pgrep -f dl350.sh >/dev/null; then echo LAUNCH_OK; pgrep -af dl350.sh; else echo LAUNCH_FAIL; tail -n 20 "$PROJ/logs/download.log"; fi
