#!/usr/bin/env python3
"""llama.cpp（~/tools/llama.cpp）への AhoLLM 対応パッチ（冪等）。

1) conversion/qwen.py: AhoLLMForCausalLM を Qwen3Model の登録名として追加し、
   rope dimension_count=16 を強制する。
2) src/models/qwen3.cpp: partial RoPE を許可し、FFN入力をポストアテンションでなく
   ブロック入力（parallel residual）にする。
"""
import re
from pathlib import Path

L = Path.home() / "tools/llama.cpp"

# --- 1) converter ---
q = L / "conversion/qwen.py"
s = q.read_text(encoding="utf-8")
if "AhoLLMForCausalLM" not in s:
    s += '''

@ModelBase.register("AhoLLMForCausalLM")
class AhoLLMModel(Qwen3Model):
    """AhoLLM-350M: Qwen3互換テンソル。RoPEは先頭16次元のみ (dimension_count=16)。"""

    model_arch = gguf.MODEL_ARCH.QWEN3

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_rope_dimension_count(16)
'''
    q.write_text(s, encoding="utf-8")
    print("patched conversion/qwen.py")
else:
    print("conversion/qwen.py already patched")

# --- 1b) arch dispatch map ---
init_py = L / "conversion/__init__.py"
si = init_py.read_text(encoding="utf-8")
if '"AhoLLMForCausalLM"' not in si:
    anchor = '"Qwen3ForCausalLM": "qwen",'
    assert si.count(anchor) == 1, f"anchor count={si.count(anchor)}"
    si = si.replace(anchor, anchor + '\n    "AhoLLMForCausalLM": "qwen",', 1)
    init_py.write_text(si, encoding="utf-8")
    print("patched conversion/__init__.py (TEXT_MODEL_MAP)")
else:
    print("conversion/__init__.py already patched")

# --- 2) runtime graph ---
c = L / "src/models/qwen3.cpp"
t = c.read_text(encoding="utf-8")
if "AhoLLM parallel residual" not in t:
    old_assert = "GGML_ASSERT(n_embd_head == n_rot);"
    assert t.count(old_assert) == 1, f"assert count={t.count(old_assert)}"
    t = t.replace(old_assert, "GGML_ASSERT(n_rot <= n_embd_head); // AhoLLM: partial RoPE")
    old_ffn = "        // feed-forward network\n        cur = build_norm(ffn_inp,"
    assert t.count(old_ffn) == 1, f"ffn count={t.count(old_ffn)}"
    t = t.replace(
        old_ffn,
        "        // feed-forward network (AhoLLM parallel residual: input is pre-attention hidden)\n"
        "        cur = build_norm(inpSA,",
    )
    c.write_text(t, encoding="utf-8")
    print("patched src/models/qwen3.cpp")
else:
    print("src/models/qwen3.cpp already patched")
print("PATCH_DONE")
