#!/usr/bin/env python3
"""本走final ckpt → safetensors を書き出す（中間変換用）。

⚠ このスクリプトが出す Qwen3Config は **数値的に互換ではない**（partial RoPE 16次元を
Qwen3実装が再現できないため、logits差分 max 11.66 を確認済み）。
正しい配布形式は `scripts/custom_model/` の AhoLLM カスタム実装（logits一致検証済み）。
このスクリプトは重みのキー変換（fused qkv分割等）の記録として残す。

使い方: python scripts/export_hf_safetensors.py
"""
import argparse, json, shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Qwen3Config

PROJ = Path(__file__).resolve().parents[1]
TOK_SRC = PROJ / "tokenizer/litgpt_T2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(PROJ / "out/main_3b_t2/final/lit_model.pth"))
    ap.add_argument("--out", default=str(PROJ / "out/export_hf"))
    args = ap.parse_args()
    SRC, OUT = Path(args.src), Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    raw = torch.load(SRC, map_location="cpu", weights_only=True)
    sd = raw["model"] if "model" in raw else raw
    out = {}
    n = 0

    def put(dst, src):
        nonlocal n
        assert src in sd, f"missing {src}"
        t = sd[src]
        if t.dtype == torch.bfloat16:
            t = t.contiguous()
        out[dst] = t
        n += 1

    put("model.embed_tokens.weight", "transformer.wte.weight")
    put("lm_head.weight", "lm_head.weight")  # tiedでも保存してよい
    for i in range(32):
        p = f"transformer.h.{i}."
        q = f"model.layers.{i}."
        put(q + "input_layernorm.weight", p + "norm_1.weight")
        put(q + "post_attention_layernorm.weight", p + "norm_2.weight")
        qkv = sd[p + "attn.qkv.weight"]
        qs, ks, vs = 15 * 64, 5 * 64, 5 * 64
        assert qkv.shape[0] == qs + ks + vs
        out[q + "self_attn.q_proj.weight"] = qkv[:qs].contiguous(); n += 1
        out[q + "self_attn.k_proj.weight"] = qkv[qs:qs + ks].contiguous(); n += 1
        out[q + "self_attn.v_proj.weight"] = qkv[qs + ks:].contiguous(); n += 1
        put(q + "self_attn.o_proj.weight", p + "attn.proj.weight")
        put(q + "self_attn.q_norm.weight", p + "attn.norm_q.weight")
        put(q + "self_attn.k_norm.weight", p + "attn.norm_k.weight")
        put(q + "mlp.gate_proj.weight", p + "mlp.fc_1.weight")  # SiLU側
        put(q + "mlp.up_proj.weight", p + "mlp.fc_2.weight")
        put(q + "mlp.down_proj.weight", p + "mlp.proj.weight")
    put("model.norm.weight", "transformer.ln_f.weight")
    # 元291テンソル + qkv分割で各層+2（32層×2=64）→ 出力は355テンソル
    assert n == 355, f"expected 355 tensors, got {n}"
    assert len(out) == 355

    cfg = Qwen3Config(
        vocab_size=32768,
        hidden_size=960,
        intermediate_size=2560,
        num_hidden_layers=32,
        num_attention_heads=15,
        num_key_value_heads=5,
        head_dim=64,
        hidden_act="silu",
        max_position_embeddings=2048,
        rms_norm_eps=1e-5,
        # LitGPTは head_size64 のうち先頭16次元だけにRoPEを適用 (config.rope_n_elem=16)
        rope_parameters={"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.25},
        # final ckptでは wte と lm_head が別値(FSDP保存でtieが外れた)。LitGPTの挙動を再現するため別保持
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        architectures=["Qwen3ForCausalLM"],
    )
    cfg.save_pretrained(OUT)
    save_file(out, OUT / "model.safetensors", metadata={"format": "pt"})

    for name in ("tokenizer.model", "tokenizer_config.json"):
        shutil.copy2(TOK_SRC / name, OUT / name)
    (OUT / "generation_config.json").write_text(json.dumps({
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
    }, indent=2) + "\n")

    print(f"EXPORT_DONE tensors={len(out)} size={(OUT/'model.safetensors').stat().st_size/1e9:.3f}GB out={OUT}")
    for k in ("model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight",
              "model.layers.0.self_attn.q_norm.weight", "lm_head.weight"):
        print(" ", k, tuple(out[k].shape), out[k].dtype)


if __name__ == "__main__":
    main()
