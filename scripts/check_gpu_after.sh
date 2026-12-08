#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# GPU解放後の再確認: nvidia-smi -L + torch CUDA計算
echo '== nvidia-smi -L =='
nvidia-smi -L 2>&1 | head -6
echo '== torch =='
~/venvs/ja350m/bin/python "$ROOT/scripts/gpu_probe.py" 2>&1 | tail -6
