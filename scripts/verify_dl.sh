#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# DL完了検証: .cacheを除いた実ファイル数・サイズ・期待内訳との照合
set -uo pipefail
RAW="$ROOT/data/raw"

for d in fw2edu/sample_10BT ja_wiki/ja/ja_wiki en/data; do
  echo "== $d =="
  find "$RAW/$d" -type f -not -path '*/.cache/*' 2>/dev/null | wc -l
  du -sh "$RAW/$d" 2>/dev/null
done

echo "== en: クロール別ファイル数 (期待: 各>=3。シャード名はクロール毎に異なるため find 採用) =="
for c in CC-MAIN-2019-43 CC-MAIN-2023-23; do
  n=$(find "$RAW/en/data/$c" -name '*.parquet' -not -path '*/.cache/*' 2>/dev/null | wc -l)
  echo "  $c: $n files"
done

echo "== ja_wiki: 期待14ファイル =="
find "$RAW/ja_wiki" -name '*.parquet' -not -path '*/.cache/*' | wc -l

echo "== fw2edu: 期待140ファイル =="
find "$RAW/fw2edu/sample_10BT" -type f -not -path '*/.cache/*' | wc -l

echo "== ログ末尾エラー =="
grep -aiE 'error|failed|miss' "$ROOT/logs/download.log" | tail -n 15
