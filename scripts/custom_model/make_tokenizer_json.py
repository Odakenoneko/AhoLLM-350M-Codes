#!/usr/bin/env python3
"""SentencePiece tokenizer.model -> tokenizer.json（fast）変換して配布フォルダへ保存。"""
import sys
from pathlib import Path
from transformers import AutoTokenizer

target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2].parent / "AhoLLM-350M-v1.0"
tok = AutoTokenizer.from_pretrained(target, local_files_only=True, trust_remote_code=True)
tok.save_pretrained(target)
print("tokenizer saved ->", target)
print("files:", sorted(p.name for p in target.iterdir()))
print("chat_template present:", tok.chat_template is not None)
if tok.chat_template:
    print(repr(tok.chat_template[:120]))
