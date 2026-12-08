# AhoLLM-350M

A 350M-class Japanese language model trained from scratch (3.0B pretraining tokens + SFT on Japanese instructions). Weights and GGUF files are on the Hub: **[oneko2222/AhoLLM-350M-v1.0](https://huggingface.co/oneko2222/AhoLLM-350M-v1.0)**

- パラメータ数: 377,553,856（`tie_word_embeddings=false` で学習・保存。設計呼称は350M級）
- 事前学習: 3.0Bトークン（最終val loss 3.098 nats/token、bpb 0.9888）
- SFT: `llm-jp/magpie-sft-v1.0` 125,749件・1エポック（val loss 2.0215）
- ライセンス: Apache-2.0（帰属表示は [`NOTICE.md`](NOTICE.md)）

## モデルを読み込む（Hugging Face）

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "oneko2222/AhoLLM-350M-v1.0"
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id, trust_remote_code=True, dtype=torch.bfloat16  # transformers>=4.56
).cuda().eval()

prompt = tok.apply_chat_template(
    [{"role": "user", "content": "こんにちは。自己紹介をしてください。"}],
    tokenize=False, add_generation_prompt=True,
)
ids = tok(prompt, return_tensors="pt").input_ids.cuda()
out = model.generate(ids, max_new_tokens=80, do_sample=True, temperature=0.7,
                     top_k=40, pad_token_id=tok.eos_token_id)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

カスタム実装（`model_type: ahollm`）を同梱しています。`trust_remote_code=True` が必要です。

## ローカルチェックポイントから会話する

WSL上でvenv（`~/venvs/ja350m` を想定）を用意したうえで、学習用チェックポイント（`out/sft_main`）から直接会話できます。

```bash
bash scripts/chat.sh sft_main
```

## GGUF

量子化済みファイルはHFリポジトリに同梱しています（F16 約722MB / Q4_K_M 約262MB）。

⚠️ 標準の llama.cpp / LM Studio では現時点で読み込めません（partial RoPE と parallel residual に未対応のため）。パッチ適用済みの llama.cpp が必要です。パッチは [`scripts/custom_model/llama_cpp_ahollm.patch`](scripts/custom_model/llama_cpp_ahollm.patch) にあり、手順はHFリポジトリのモデルカード「GGUF」節を参照してください。

## 再現手順の概要

1. データ取得: `scripts/01_download_data.sh`
2. トークナイザ学習と比較: `scripts/03_train_tokenizers.py`
3. 事前学習データ整形と重複排除: `scripts/prepare_main_data.py` → DataTrove (`scripts/prepare_dedup_input.py`, `run_datatrove_dedup.py`, `convert_dedup_to_txt.py`)
4. 事前学習: `scripts/run_main_3b.sh`（WSL/2GPU前提）
5. SFT: `scripts/prepare_sft_data.py` → `scripts/run_sft_pilot.sh`（パイロット）→ `scripts/run_sft_main.sh`
6. 配布形式への変換: `scripts/custom_model/assemble_publish.py`

各スクリプトはリポジトリルートからの相対パスで動作します（venvは `~/venvs/ja350m` を想定）。

## リポジトリ構成

```
configs/           モデル・学習設定
docs/PROJECT_LOG.md  作業ログ（旧README）
reports/           日別レポート（Day -1〜Day 6）
scripts/           学習・前処理・評価・変換スクリプト
tokenizer/         トークナイザ比較と判定記録（実体はHFリポジトリに同梱）
```

データ本体（`data/`）、チェックポイント（`out/`）、ログ（`logs/`）は含みません（`.gitignore` 参照）。

## 学習データとライセンス

| ソース | ライセンス |
|---|---|
| `hotchpotch/fineweb-2-edu-japanese` | ODC-By 1.0 |
| `HuggingFaceFW/fineweb-edu` | ODC-By 1.0 |
| LLM-jp Corpus v3 `ja_wiki` | CC BY-SA 3.0 |
| LLM-jp Corpus v3 `code_stack` | リポジトリ毎（採取範囲は permissive 系が約99%） |
| `llm-jp/magpie-sft-v1.0` (SFT) | Apache-2.0 |

帰属表示は [`NOTICE.md`](NOTICE.md) にまとめています。

## 評価と限界

- 事前学習 最終val loss **3.098**（bpb **0.9888**、ランダム初期値は10.397）
- 分割val loss（スポット計測）: 日本語 3.2304 / 英語 2.9682
- llm-jp-eval は未実施
- 事実誤りや文章の反復が残ります。コンテキスト長は2048トークンです

## ライセンス

Apache License 2.0（[`LICENSE`](LICENSE) 参照）。データ出典への帰属は [`NOTICE.md`](NOTICE.md) を参照してください。
