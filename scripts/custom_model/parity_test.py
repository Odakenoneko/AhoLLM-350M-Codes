#!/usr/bin/env python3
"""LitGPT版とAhoLLMカスタムHF実装の logits 一致検証（float32・TF32無効）。"""
import torch
from pathlib import Path
from litgpt.config import Config as LitGPTConfig
from litgpt.model import GPT
from transformers import AutoModelForCausalLM

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(42)

P = Path(__file__).resolve().parents[2]
raw = torch.load(P / "out/sft_main/lit_model.pth", map_location="cpu", weights_only=True)
cfg = LitGPTConfig(name="x", block_size=2048, vocab_size=32768, padded_vocab_size=32768,
                   n_layer=32, n_embd=960, n_head=15, n_query_groups=5, head_size=64,
                   intermediate_size=2560, mlp_class_name="LLaMAMLP", norm_class_name="RMSNorm",
                   norm_eps=1e-5, norm_qk=True, norm_qk_type="default", rope_base=10000,
                   bias=False, attn_bias=False)
dev = "cuda" if torch.cuda.is_available() else "cpu"
m1 = GPT(cfg); m1.load_state_dict(raw["model"]); m1.to(dev).eval()

import sys
target = Path(sys.argv[1]) if len(sys.argv) > 1 else P / "out/ahollm_test"
m2 = AutoModelForCausalLM.from_pretrained(
    target, local_files_only=True, trust_remote_code=True,
    dtype=torch.float32,
).to(dev).eval()

idx = torch.randint(0, 1000, (2, 32), device=dev)
with torch.no_grad():
    a = m1(idx).float()
    b = m2(idx).logits.float()
d = (a - b).abs()
top1 = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
print(f"device={dev} shapes={tuple(a.shape)}/{tuple(b.shape)}")
print(f"MAX DIFF={d.max().item():.6f} MEAN DIFF={d.mean().item():.6f} TOP1_AGREE={top1:.4f}")
print("PARITY_PASS" if d.max().item() < 0.05 else "PARITY_FAIL")

# generate() が壊れていないかも確認（短い）
try:
    with torch.no_grad():
        g = m2.generate(idx[:, :4], max_new_tokens=3, do_sample=False, pad_token_id=0)
    print("GENERATE_OK shape=", tuple(g.shape))
except Exception as e:
    print("GENERATE_FAIL", type(e).__name__, str(e)[:200])
