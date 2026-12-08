#!/usr/bin/env python3
"""SFT済みモデルでチャット形式の生成を確認。

使い方: python scripts/smoke_chat.py [tag]
"""
import sys, torch, time
from pathlib import Path
import sentencepiece as spm
from litgpt.config import Config
from litgpt.model import GPT

P = Path(__file__).resolve().parents[1]
tag = sys.argv[1] if len(sys.argv) > 1 else "sft_pilot"
cfg = Config(name="ja350m-mobilellm", block_size=2048, vocab_size=32768, padded_vocab_size=32768,
             n_layer=32, n_embd=960, n_head=15, n_query_groups=5, head_size=64,
             intermediate_size=2560, mlp_class_name="LLaMAMLP", norm_class_name="RMSNorm",
             norm_eps=1e-5, norm_qk=True, norm_qk_type="default", rope_base=10000,
             bias=False, attn_bias=False)
raw = torch.load(P / f"out/{tag}/lit_model.pth", map_location="cpu", weights_only=True)
m = GPT(cfg); m.load_state_dict(raw["model"] if "model" in raw else raw)
dev = "cuda" if torch.cuda.is_available() else "cpu"
m.to(dev).eval()
sp = spm.SentencePieceProcessor(model_file=str(P / "tokenizer/litgpt_T2/tokenizer.model"))


def chat(user, n=100, temperature=0.7):
    prompt = f"### ユーザー:\n{user}\n### アシスタント:\n"
    ids = [sp.bos_id()] + sp.encode(prompt, out_type=int)
    x = torch.tensor(ids, device=dev).unsqueeze(0)
    out = []
    with torch.no_grad():
        for _ in range(n):
            lg = m(x)[0, -1].float() / temperature
            v, ix = lg.topk(40)
            nxt = int(ix[torch.multinomial(torch.softmax(v, -1), 1).item()])
            if nxt == sp.eos_id():
                break
            out.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device=dev)], 1)
    return sp.decode(out)


for u in ["こんにちは。自己紹介をしてください。", "日本で一番高い山は？", "今日の気分は？"]:
    t0 = time.time()
    print(f"\n--- {u} ({time.time()-t0:.1f}s) ---\n{chat(u)}")
print("\nCHAT_SMOKE_DONE")
