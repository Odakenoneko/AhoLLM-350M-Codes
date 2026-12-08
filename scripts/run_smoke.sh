#!/usr/bin/env bash
# スモークテスト: トークナイザT1/T2比較を迷你データで全工程実行
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/venvs/ja350m/bin:$PATH"
python "$ROOT/scripts/03_train_tokenizers.py" --smoke
