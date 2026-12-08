# NOTICE — AhoLLM-350M v1.0

This model was trained on data from the sources below. The training data
itself is **not** redistributed in this folder.

License of the weights and code in this folder: **Apache License 2.0**
(see the accompanying `LICENSE` file), with the attributions below for the
training-data sources. The training data itself is not redistributed here.

Operator position: the Apache-2.0 license applies to the weights/code in
this folder; the licenses of the training data are addressed through the
attributions below and are not understood to transfer to the weights
(consistent with precedent such as the LLM-jp-3 models released under
Apache-2.0 despite training on mixed-license corpora).

日本語要約: 重みと同梱コードは Apache-2.0 です。学習データ自体は同梱しません。
帰属表示として、FineWeb系2件（ODC-By 1.0）、日本語Wikipedia（CC BY-SA 3.0）、
code_stack（リポジトリ毎のライセンス。採取範囲は permissive 系が約99%）、
SFTデータ magpie（Apache-2.0）を下記に記載しています。

## Pretraining data (3B tokens)

### 1. FineWeb-Edu (English)
- Source: `HuggingFaceFW/fineweb-edu` (subsets `data/CC-MAIN-2019-43`,
  `data/CC-MAIN-2023-23`)
- License: Open Data Commons Attribution License 1.0 (ODC-By 1.0)
  <https://opendatacommons.org/licenses/by/1-0/>
- Attribution: Contains information from FineWeb-Edu which is made
  available under the ODC Attribution License.
  (© the respective data creators / contributors via FineWeb-Edu.)

### 2. FineWeb-2-Edu Japanese
- Source: `hotchpotch/fineweb-2-edu-japanese` (`sample_10BT` subset)
- License: Open Data Commons Attribution License 1.0 (ODC-By 1.0)
- Attribution: Contains information from fineweb-2-edu-japanese which is
  made available under the ODC Attribution License.
  (© the respective data creators / contributors via fineweb-2-edu-japanese.)

### 3. LLM-jp Corpus v3 — ja_wiki subset
- Source (original): LLM-jp Corpus v3, NII LLMC GitLab
  <https://gitlab.llm-jp.nii.ac.jp/datasets/llm-jp-corpus-v3>
  (accessed via the Hugging Face mirror `chatblanc-ciel/llm-jp-corpus-v3`)
- Content: Japanese Wikipedia (20230720 dump)
- License: CC BY-SA 3.0 <https://creativecommons.org/licenses/by-sa/3.0/>
- Attribution: Wikipedia contributors.
  (日本語版ウィキペディアの寄稿者。本文は CC BY-SA 3.0 で利用許諾されます。)

### 4. LLM-jp Corpus v3 — code/code_stack subset
- Source (original): as above; content from BigCode "the Stack v1"
- License: **per-repository licenses** (varies by source repository)
- For the portion actually sampled for training (44,970 documents,
  ~254 MB of text), the recorded repository licenses in the dataset
  metadata are dominated by permissive licenses
  (Apache-2.0 ≈41%, MIT ≈28%, Clarified Artistic ≈12%, BSD family ≈8%,
  Unlicense/MIT-0/CC0 ≈5%; one document under
  CNRI-Python-GPL-Compatible; no GPL-family copyleft licenses found
  in the sampled range). Metadata is originating-repository information
  from The Stack and is approximate.

## SFT data (chat)

### 5. LLM-jp Magpie SFT v1.0
- Source: `llm-jp/magpie-sft-v1.0` (`magpie-sft-v1.0.jsonl`, 125,749 train rows used)
- License: Apache License 2.0 <http://www.apache.org/licenses/LICENSE-2.0>
- © LLM-jp. Per the dataset card, instructions were generated with
  `cyberagent/calm3-22b-chat` and responses with
  `Qwen/Qwen2.5-32B-Instruct` using the Magpie method.

## Notes

- Approximate sampled amounts (pre-dedup, by sampling caps):
  FineWeb-2-Edu-Japanese ≈3.0 GB text, ja_wiki ≈1.1 GB,
  FineWeb-Edu ≈2.2 GB, code_stack ≈0.25 GB; final pretraining corpus
  after deduplication: 6.19 GB / 1,206,473 documents.
- The pilot SFT dataset (`Japanese-SFT-Qwen3.8-27B-10K`, Apache-2.0) was
  used only for an experiment and is **not** part of this model.
