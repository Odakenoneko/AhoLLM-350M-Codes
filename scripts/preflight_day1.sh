#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Day-1フル実行前の最終プリフライト（起動はしない。合図前にこれを通す）
set -uo pipefail
PY="$HOME/venvs/ja350m/bin/python"
RAW="$ROOT/data/raw"
PROJ="$ROOT"
OK=0; NG=0
check() { if eval "$2" >/dev/null 2>&1; then echo "  [OK]   $1"; OK=$((OK+1)); else echo "  [NG]   $1"; NG=$((NG+1)); fi; }

echo '== 入力データ =='
n1=$(find "$RAW/fw2edu/sample_10BT" -name '*.parquet' 2>/dev/null | wc -l)
n2=$(find "$RAW/ja_wiki/ja/ja_wiki" -name '*.parquet' 2>/dev/null | wc -l)
n3=$(find "$RAW/en/data" -name '*.parquet' -not -path '*/.cache/*' 2>/dev/null | wc -l)
n4=$(find "$RAW/code/code_stack" -name '*.parquet' 2>/dev/null | wc -l)
echo "  fw2edu=$n1 / ja_wiki=$n2 / en=$n3 / code=$n4"
[ "$n1" -eq 140 ] && OK=$((OK+1)) || { echo '  [NG] fw2edu≠140'; NG=$((NG+1)); }
[ "$n2" -eq 14 ] && OK=$((OK+1)) || { echo '  [NG] ja_wiki≠14'; NG=$((NG+1)); }
[ "$n3" -eq 6 ] && OK=$((OK+1)) || { echo '  [NG] en≠6'; NG=$((NG+1)); }
[ "$n4" -ge 2 ] && OK=$((OK+1)) || { echo '  [NG] code<2'; NG=$((NG+1)); }

echo '== スクリプト =='
check '03_train_tokenizers.py 存在' "[ -f '$PROJ/scripts/03_train_tokenizers.py' ]"
check 'run_full_day1.sh 存在' "[ -f '$PROJ/scripts/run_full_day1.sh' ]"
check 'run_full_day1.sh 構文OK' "bash -n '$PROJ/scripts/run_full_day1.sh'"
check '03_train_tokenizers.py 構文OK' "$PY -m py_compile '$PROJ/scripts/03_train_tokenizers.py'"

echo '== 依存 =='
for m in pyarrow fugashi sentencepiece; do check "$m import" "$PY -c 'import $m'"; done
check 'fugashi MeCab実働' "$PY -c \"import fugashi; fugashi.GenericTagger('-r /dev/null -d /var/lib/mecab/dic/ipadic-utf8')\""

echo '== リソース =='
echo '  メモリ:'; free -h | head -2 | sed 's/^/       /'
echo -n '  WSL ext4 /tmp 空き: '; df -h /tmp | tail -1 | awk '{print $4}'
echo -n '  ディスク空き: '; df -h "$ROOT" | tail -1 | awk '{print $4}'

echo '== 実行中プロセス =='
pgrep -af '03_train_tokenizers.py' | grep -v pgrep || echo '  なし'

echo ""
echo "PREFLIGHT: OK=$OK NG=$NG"
[ "$NG" -eq 0 ] && echo '→ 合図待ち。起動コマンドは README Day-1 節' || echo '→ NGを解消してから合図'
