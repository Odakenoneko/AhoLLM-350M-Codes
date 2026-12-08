#!/usr/bin/env python3
"""Day-0 パイロット準備: LitGPT TextFiles用のtxt分割 + トークナイザ配置。

元データ: /tmp/corpus_T2_raw.txt（Day-1フルで生成した学習コーパス2.4GB）
出力:
  data/pilot_txt/train_00..03.txt, val.txt  (各約20k行≈100MB)
  tokenizer/litgpt_T2/tokenizer.model + tokenizer_config.json
"""
import json, os, shutil
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
SRC = Path("/tmp/corpus_T2_raw.txt")
TXT = PROJ / "data/pilot_txt"
TOK = PROJ / "tokenizer/litgpt_T2"
N_LINES = 100_000       # 20k×5 = 約500MB → 約130Mトークン (pilot十分)
PER_FILE = 20_000

TXT.mkdir(parents=True, exist_ok=True)
for old in TXT.glob("*.txt"):
    old.unlink()

names = ["val.txt"] + [f"train_{i:02d}.txt" for i in range(4)]
handles = {n: open(TXT / n, "w", encoding="utf-8") for n in names}
count = {n: 0 for n in names}
order = names[1:] + names[:1]  # val は最後（先頭ファイルでも可だが訓練4本を先に）

with open(SRC, encoding="utf-8") as fh:
    for i, line in enumerate(fh):
        if i >= N_LINES:
            break
        n = order[i % len(order)]
        handles[n].write(line)
        count[n] += 1
for h in handles.values():
    h.close()

TOK.mkdir(parents=True, exist_ok=True)
shutil.copy2(PROJ / "tokenizer/T2_raw.model", TOK / "tokenizer.model")
with open(TOK / "tokenizer_config.json", "w") as fh:
    json.dump({"add_bos_token": True, "tokenizer_class": "SentencePieceTokenizer"}, fh)

import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file=str(TOK / "tokenizer.model"))
print("tokenizer: vocab", sp.vocab_size(), "bos", sp.bos_id(), "eos", sp.eos_id())

for n in names:
    p = TXT / n
    print(f"{n:12s} {count[n]:>7,} lines  {p.stat().st_size/1e6:.0f}MB")
print("PREP_PILOT_DONE")
