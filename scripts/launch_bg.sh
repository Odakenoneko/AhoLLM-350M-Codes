#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 汎detachedランチャー: launch_bg.sh <実行するbashスクリプトの絶対パス> <ログ名(.log)>
# 起動例: wsl.exe -- bash -lc "tr -d '\r' < "$ROOT/scripts/launch_bg.sh" > /tmp/launch_bg.sh; bash /tmp/launch_bg.sh /path/to/src.sh pip_prep.log"
set -uo pipefail
[ $# -eq 2 ] || { echo "usage: launch_bg.sh <src.sh> <logname.log>"; exit 1; }

PROJ="$ROOT"
SRC="$1"; LOGNAME="$2"
TMP="/tmp/${LOGNAME%.log}.sh"

[ -f "$SRC" ] || { echo "src not found: $SRC"; exit 1; }
tr -d '\r' < "$SRC" > "$TMP"
export PATH="$HOME/venvs/ja350m/bin:$PATH"

setsid nohup bash "$TMP" > "$PROJ/logs/$LOGNAME" 2>&1 < /dev/null &
sleep 3
if pgrep -f "$TMP" >/dev/null; then echo LAUNCH_OK; pgrep -af "$TMP"; else echo LAUNCH_FAIL; tail -n 20 "$PROJ/logs/$LOGNAME"; fi
