#!/usr/bin/env python3
"""配布フォルダ（AhoLLM-350M-v1.0）の読み込み・生成・テンプレート検証。"""
import sys, torch
from pathlib import Path
import sentencepiece as spm
from transformers import AutoModelForCausalLM

target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2].parent / "AhoLLM-350M-v1.0"
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(
    target, local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16
).to(dev).eval()
sp = spm.SentencePieceProcessor(model_file=str(target / "tokenizer.model"))

prompt = "### ユーザー:\nこんにちは。自己紹介をしてください。\n### アシスタント:\n"
ids = [sp.bos_id()] + sp.encode(prompt, out_type=int)
x = torch.tensor([ids], device=dev)
with torch.no_grad():
    out = model.generate(x, max_new_tokens=60, do_sample=False, pad_token_id=0)
print("GREEDY:", sp.decode(out[0, len(ids):].tolist()))

try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(target, local_files_only=True)
    msgs = [{"role": "user", "content": "テスト"}]
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    print("AUTO_TOKENIZER_OK template rendered:", repr(rendered[:80]))
except Exception as e:
    print("AUTO_TOKENIZER_FAIL (sentencepiece直接利用が確実):", type(e).__name__, str(e)[:160])
print("VERIFY_PUBLISH_DONE")
