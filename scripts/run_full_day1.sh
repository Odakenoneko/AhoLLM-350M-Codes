#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Day-1 フル実行の入口（合図でこれを回すだけ）
# 1) codeシャード保証（chatblanc-cielミラー・2ファイル約244MB・resume可）
# 2) 03_train_tokenizers.py --full （日1.5GB+英0.8GB+code0.2GB → T1/T2学習 → comparison.md）
set -uo pipefail
export PATH="$HOME/venvs/ja350m/bin:$PATH"
RAW="$ROOT/data/raw"
CODE_DIR="$RAW/code/code_stack"

mkdir -p "$CODE_DIR"
have=$(find "$CODE_DIR" -name '*.parquet' 2>/dev/null | wc -l)
if [ "$have" -lt 2 ]; then
  echo "== codeシャード確保 =="
  # ※--local-dir は $RAW（repo内パス "code/code_stack/..." がそのまま展開される。
  #    $RAW/code にすると code/code/code_stack と二重になる罠は2026-12-01に踏んだ済み）
  for i in 00000 00001; do
    f="code/code_stack/train-${i}-of-00697.parquet"
    HF_HUB_DISABLE_XET=1 hf download chatblanc-ciel/llm-jp-corpus-v3 \
      "$f" --repo-type dataset --local-dir "$RAW" || echo "   失敗: $f (再実行でresume)"
  done
else
  echo "== codeシャード充足 ($have files) =="
fi

echo "== Day-1 full 開始 =="
python "$ROOT/scripts/03_train_tokenizers.py" --full
