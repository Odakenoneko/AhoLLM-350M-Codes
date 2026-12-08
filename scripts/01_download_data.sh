#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Day -2: データダウンロード（設計書§4 / dataset_examples §1）
# 実行場所: WSL。CPU/IOのみ — ローカルLLMと並行してOK
# 使い方:
#   bash "01_download_data.sh" all        # 3ソース順次
#   bash "01_download_data.sh" fw2edu|wiki|en|verify
set -uo pipefail

ROOT="$ROOT"
RAW="$ROOT/data/raw"
mkdir -p "$RAW"/{fw2edu,ja_wiki,en}

# huggingface-cli が新版では `hf` に移行。両対応
HFCLI=$(command -v hf || command -v huggingface-cli) || { echo "huggingface-cli/hf 未インストール。まずvenv構築"; exit 1; }

dl_fw2edu() {
  echo "== [1/3] fineweb-2-edu-japanese sample_10BT（日本語主軸・約37GB圧縮）=="
  # 2026-12-01: xet転送(CAS)で中断したため HF_HUB_DISABLE_XET=1 でHTTPDLに切替。resumeは自動
  HF_HUB_DISABLE_XET=1 "$HFCLI" download hotchpotch/fineweb-2-edu-japanese --repo-type dataset \
    --include "sample_10BT/*" --local-dir "$RAW/fw2edu"
}

dl_en() {
  echo "== [3/3] 英語リプレイ FineWeb-Edu（sample-10BTは廃止済み→CC-MAIN部分DL）=="
  # 2026-12-01 API検証: sample系は無くなり data/CC-MAIN-*/train-*.parquet（約2.4GB/ファイル）構造に移行。
  # 目的量は0.6〜0.8Bトークン。まず2クロール×3ファイル≒14GB。トークン化時に実測し不足分は追記、超過分はパッキングで切る。
  # 2026-12-01: hf CLI 2.5 は [0-2] をグロブ解釈せずリテラルURL化して404 → ファイル名を明示列挙した
  HF_HUB_DISABLE_XET=1 "$HFCLI" download HuggingFaceFW/fineweb-edu --repo-type dataset \
    --include "data/CC-MAIN-2019-43/train-00000-of-00016.parquet" \
              "data/CC-MAIN-2019-43/train-00001-of-00016.parquet" \
              "data/CC-MAIN-2019-43/train-00002-of-00016.parquet" \
              "data/CC-MAIN-2023-23/train-00000-of-00016.parquet" \
              "data/CC-MAIN-2023-23/train-00001-of-00016.parquet" \
              "data/CC-MAIN-2023-23/train-00002-of-00016.parquet" \
    --local-dir "$RAW/en"
}

dl_wiki() {
  echo "== [2/3] llm-jp-corpus v3 ja_wiki =="
  # 2026-12-01: NII GitLab raw配信は全面500エラー（LFS基盤の不調・GET/range/API全滅）。
  #   HFミラー chatblanc-ciel/llm-jp-corpus-v3 が健在 → ja_wiki 14ファイル(parquet再変換) 3.5GB を採用。
  #   ※parquetはjsonl.gzの再詰め合わせと推定。学習前に件数・内容整合を tokenization時に検証すること（README宿題）。
  HF_HUB_DISABLE_XET=1 "$HFCLI" download chatblanc-ciel/llm-jp-corpus-v3 --repo-type dataset \
    --include "ja/ja_wiki/*" --local-dir "$RAW/ja_wiki" || {
      echo "   HFミラー失敗。NII GitLabは現在500不可。後日再試行 or llm-jp v4 (Podtech/llm-jp-corpus-v4-ja_wiki) 代替"; }
}

verify() {
  echo "== DL状況サマリ =="
  du -sh "$RAW"/* 2>/dev/null
  echo "-- ファイル数 --"
  for d in fw2edu ja_wiki en; do echo "$d: $(find "$RAW/$d" -type f | wc -l) files"; done
}

case "${1:-all}" in
  fw2edu) dl_fw2edu ;;
  wiki)   dl_wiki ;;
  en)     dl_en ;;
  verify) verify ;;
  all)    dl_fw2edu; dl_wiki; dl_en; verify ;;
  *) echo "usage: $0 [all|fw2edu|wiki|en|verify]"; exit 1 ;;
esac
