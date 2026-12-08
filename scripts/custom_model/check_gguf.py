#!/usr/bin/env python3
"""GGUF メタデータ検証（arch / rope dimension_count / テンソル数）。"""
import sys
from pathlib import Path
import gguf

f = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "tools/ahollm-350m-v1.0-f16.gguf"
r = gguf.GGUFReader(str(f))
print(f"file={f} size={f.stat().st_size/1e6:.1f}MB tensors={len(r.tensors)}")
want = [
    "general.architecture", "general.name", "qwen3.context_length",
    "qwen3.embedding_length", "qwen3.block_count", "qwen3.attention.head_count",
    "qwen3.attention.head_count_kv", "qwen3.attention.key_length",
    "qwen3.rope.dimension_count", "qwen3.rope.freq_base", "qwen3.feed_forward_length",
]
fields = {}
for k, v in r.fields.items():
    try:
        fields[k] = v.parts[-1].tolist() if hasattr(v.parts[-1], "tolist") else str(v.parts[-1])
    except Exception:
        fields[k] = "?"
for w in want:
    print(f"  {w} = {fields.get(w, '(missing)')}")
print("  tokenizer.ggml.model =", fields.get("tokenizer.ggml.model"))
print("  tokenizer.ggml.tokens =", len(fields.get("tokenizer.ggml.tokens", [])))
