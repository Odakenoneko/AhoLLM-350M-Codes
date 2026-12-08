#!/usr/bin/env python3
"""Baseモデルの生成スモークテスト（final ckptを直接読み、日本語を生成）。

使い方: python scripts/smoke_generate.py
"""
import torch, time
from pathlib import Path
import sentencepiece as spm
from litgpt.config import Config
from litgpt.model import GPT

P = Path(__file__).resolve().parents[1]
CKPT = P / "out/main_3b_t2/final/lit_model.pth"
TOK = P / "tokenizer/litgpt_T2/tokenizer.model"

cfg = Config(
    name="ja350m-mobilellm", block_size=2048, vocab_size=32768, padded_vocab_size=32768,
    n_layer=32, n_embd=960, n_head=15, n_query_groups=5, head_size=64,
    intermediate_size=2560, mlp_class_name="LLaMAMLP", norm_class_name="RMSNorm",
    norm_eps=1e-5, norm_qk=True, norm_qk_type="default", rope_base=10000,
    bias=False, attn_bias=False,
)
raw = torch.load(CKPT, map_location="cpu", weights_only=True)
model = GPT(cfg)
model.load_state_dict(raw["model"])
dev = "cuda" if torch.cuda.is_available() else "cpu"
model.to(dev).eval()
sp = spm.SentencePieceProcessor(model_file=str(TOK))


def generate(prompt, n=60, temperature=0.8, top_k=50):
    ids = [sp.bos_id()] + sp.encode(prompt, out_type=int)
    x = torch.tensor(ids, dtype=torch.long, device=dev).unsqueeze(0)
    out = []
    with torch.no_grad():
        for _ in range(n):
            logits = model(x)[0, -1].float() / temperature
            vals, idx = logits.topk(top_k)
            probs = torch.softmax(vals, dim=-1)
            nxt = int(idx[torch.multinomial(probs, 1).item()])
            if nxt == sp.eos_id():
                break
            out.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device=dev)], dim=1)
    return sp.decode(out)


prompts = [
    "日本の首都は",
    "今日は良い天気です。散歩に",
    "機械学習とは",
]
print(f"device={dev} params={sum(p.numel() for p in model.parameters()):,}")
for p_ in prompts:
    t0 = time.time()
    text = generate(p_)
    print(f"\n--- prompt: {p_} ({time.time()-t0:.1f}s) ---\n{text}")
print("\nSMOKE_GENERATE_DONE")
