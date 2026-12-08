#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 本走のckptを最新1個だけ残す（実行中でも安全: resume探索は起動時のみ）。
# 使い方: bash scripts/keep_latest_ckpt.sh [out_dir]
set -uo pipefail
D="${1:-$ROOT/out/main_3b_t2}"
LOG="$ROOT/logs/ckpt_cleanup.log"
echo "$(date '+%F %T') === keep_latest_ckpt: $D ===" | tee -a "$LOG"

# mtime順に並べ、最新1個と直近60秒以内に更新されたもの（書き込み中）は残す
# パスに空白を含むので awk の $2 は使わずタブ区切り cut -f2- で残す
mapfile -t dirs < <(find "$D" -maxdepth 1 -type d -name 'step-*' -printf '%T@\t%p\n' | sort -n | cut -f2-)
echo "before: ${#dirs[@]} ckpts" | tee -a "$LOG"
if [ "${#dirs[@]}" -le 1 ]; then
  echo 'nothing to delete' | tee -a "$LOG"; exit 0
fi
keep="${dirs[-1]}"
now=$(date +%s)
for d in "${dirs[@]}"; do
  [ "$d" = "$keep" ] && continue
  m=$(stat -c %Y "$d")
  if [ $((now - m)) -lt 60 ]; then
    echo "SKIP (recently modified): $d" | tee -a "$LOG"
    continue
  fi
  rm -rf "$d"
  echo "deleted: $(basename "$d")" | tee -a "$LOG"
done
echo "kept: $(basename "$keep")" | tee -a "$LOG"
df -h "$ROOT" | tail -1 | tee -a "$LOG"
