#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 環境チェック — 設計書§5 の実行前ゲート
# 使い方: bash scripts/env_check.sh
set -uo pipefail

PY="$HOME/venvs/ja350m/bin/python"  # システムのpython3ではなくvenvのtorchを見る（2026-12-01修正）
PASS=0; FAIL=0
ok()   { echo "  [PASS] $1"; PASS=$((PASS+1)); }
bad()  { echo "  [FAIL] $1"; FAIL=$((FAIL+1)); }
warn() { echo "  [WARN] $1"; }

echo "== GPU (WSL) =="
if nvidia-smi -L >/dev/null 2>&1; then
  N=$(nvidia-smi -L | wc -l)
  if [ "$N" -ge 2 ]; then ok "GPU x$N 可視"; else bad "GPUが${N}個のみ（x2必要）"; fi
  nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu,power.limit \
    --format=csv,noheader | sed 's/^/       /'
else
  bad "WSLからGPU不可視（ローカルLLM占有中 or wsl --shutdown 必要）"
fi

echo "== Python / torch =="
if $PY -c "import torch" 2>/dev/null; then
  TV=$($PY -c 'import torch; print(torch.__version__)')
  CA=$($PY -c 'import torch; print(int(torch.cuda.is_available()))')
  CD=$($PY -c 'import torch; print(torch.cuda.device_count())')
  if [ "$CA" = "1" ] && [ "$CD" -ge 2 ]; then ok "torch $TV / CUDA可視 x$CD"; else bad "torch $TV / cuda.is_available=$CA devices=$CD"; fi
else
  warn "torch 未インストール（venv構築待ち）"
fi

echo "== ディスク =="
FREE_D=$(df --output=avail -BG "$ROOT" | tail -1 | tr -d ' G')
[ "$FREE_D" -ge 80 ] && ok "ディスク空き ${FREE_D}GB（必要≥80GB）" || bad "ディスク空き ${FREE_D}GB 不足"

echo "== ネットワーク =="
HF=$(curl -sI -m 10 https://huggingface.co | head -n1 | awk '{print $2}')
[ "$HF" = "200" ] && ok "huggingface.co 到達 (HTTP $HF)" || bad "huggingface.co 到達不能 ($HF)"

echo "== mmap速度テスト（設計書§5: NTFS経由mmap極端に遅い件）=="
TMPF="$ROOT/logs/.mmap_test.bin"
if [ -f "$TMPF" ]; then
  $PY - "$TMPF" <<'PY'
import mmap, os, sys, time
p = sys.argv[1]
t0 = time.time(); fd = open(p, 'rb'); mm = mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ)
s = 0
for off in range(0, min(os.path.getsize(p), 512*1024*1024), 4096): s += mm[off]
dt = time.time() - t0; mm.close(); fd.close()
mbps = (min(os.path.getsize(p), 512*1024*1024) / dt) / 1e6
print(f"       seqread+mmap: {mbps:.0f} MB/s {'(OK)' if mbps > 100 else '(遅い→ext4コピー検討)'}")
PY
else
  echo "  （logs/.mmap_test.bin 生成後に実行。1GBのダミファイル: dd if=/dev/zero of='...logs/.mmap_test.bin' bs=1M count=1024）"
fi

echo ""
echo "結果: PASS=$PASS FAIL=$FAIL"
[ "$FAIL" -eq 0 ] && echo "→ ゲート通過。GPU工程へ進んでよい（ローカルLLM停止済みか再確認）" || echo "→ FAILを解消してから学習工程へ"
