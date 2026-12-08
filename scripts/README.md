# scripts 索引

## 現役（このフォルダ直下）

| 種別 | ファイル |
|---|---|
| 環境ゲート | `env_check.sh`, `check_gpu_after.sh`, `gpu_identity.py` |
| 起動 | `launch_bg.sh`, `run_main.py`, `run_main_3b.sh`, `run_pilot.py`, `run_tok_compare.py`, `run_tok_t{1,2}.sh` |
| データ準備 | `01_download_data.sh`, `prepare_main_data.py`, `prepare_dedup_input.py`, `run_datatrove_dedup.py`, `run_datatrove_full.sh`, `convert_dedup_to_txt.py`, `prepare_tok_arm.py`, `prepare_pilot.py`, `03_train_tokenizers.py` |
| 評価/変換 | `analyze_tok_compare.py`, `summarize_eval.py`, `smoke_generate.py`, `export_hf_safetensors.py`, `keep_latest_ckpt.sh` |
| ベンチ（記録用） | `run_bench_*.sh`, `run_eff_bench.sh`, `run_eff_combo.sh` |

## アーカイブ（`archive/`）

GPU/SLI調査・ドライバリセット・依存導入・HF/probe 等の使い捨てスクリプト。
再現が必要な場合は `archive/` から参照すること（レポート内の旧パスは概ねここに移動済み）。

※`gpu_identity.py` / `check_gpu_after.sh` / `env_check.sh` は現役なので移動していない。
