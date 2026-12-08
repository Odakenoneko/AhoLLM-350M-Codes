#!/usr/bin/env python3
"""valを日本語/英語に分類し、分割ごとのlossをスポット計測（各最大300docs）。"""
import math, re, torch
import torch.nn.functional as F
import sentencepiece as spm
from pathlib import Path
from transformers import AutoModelForCausalLM

P = Path(__file__).resolve().parents[2]
TARGET = Path(__file__).resolve().parents[2].parent / "AhoLLM-350M-v1.0"
dev = "cuda"
model = AutoModelForCausalLM.from_pretrained(TARGET, local_files_only=True,
                                             trust_remote_code=True, dtype=torch.bfloat16).to(dev).eval()
sp = spm.SentencePieceProcessor(model_file=str(TARGET / "tokenizer.model"))

JP = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
LAT = re.compile(r"[A-Za-z]")


def bucket(line):
    nj = len(JP.findall(line))
    nl = len(LAT.findall(line))
    if nj >= 10 and nj >= 0.5 * max(1, nj + nl):
        return "ja"
    if nl >= 20 and nj < 10:
        return "en"
    return "other"


groups = {"ja": [], "en": [], "other": []}
with open(P / "data/main_txt/val.txt", encoding="utf-8") as fh:
    for line in fh:
        line = line.rstrip("\n")
        if line:
            groups[bucket(line)].append(line)
print({k: len(v) for k, v in groups.items()})

for name in ("ja", "en"):
    all_docs = groups[name]
    step = max(1, len(all_docs) // 300)
    docs = all_docs[::step][:300]
    tot_loss, tot_tok = 0.0, 0
    with torch.no_grad():
        for d in docs:
            ids = [sp.bos_id()] + sp.encode(d, out_type=int)
            ids = ids[:2048]
            if len(ids) < 2:
                continue
            x = torch.tensor([ids], device=dev)
            logits = model(x).logits
            loss = F.cross_entropy(logits[0, :-1].float(), x[0, 1:])
            tot_loss += loss.item() * (len(ids) - 1)
            tot_tok += len(ids) - 1
    mean = tot_loss / tot_tok
    print(f"{name}: docs={len(docs)} tokens_scored={tot_tok:,} loss={mean:.4f} ppl={math.exp(mean):.2f}")
print("SPLIT_EVAL_DONE")
