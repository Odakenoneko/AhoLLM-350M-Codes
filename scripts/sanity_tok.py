#!/usr/bin/env python3
# 事前サニティ: MeCab(IPAdicバイナリ)×fugashi の実働経路を確定する
import os, fugashi, sentencepiece as spm

DIC = "/var/lib/mecab/dic/ipadic-utf8"
print("system.dic:", os.path.getsize(f"{DIC}/system.dic") if os.path.exists(f"{DIC}/system.dic") else "なし")

tagger = None
for name, mk in [
    ("Tagger(既定mecabrc)", lambda: fugashi.Tagger()),
    ("Tagger(ipadic-utf8明示)", lambda: fugashi.Tagger("-r /dev/null -d " + DIC)),
    ("GenericTagger(ipadic-utf8)", lambda: fugashi.GenericTagger("-r /dev/null -d " + DIC)),
]:
    try:
        tagger = mk()
        print("WORKING:", name)
        break
    except Exception as e:
        print("fail:", name, "->", str(e).splitlines()[0] if str(e) else type(e).__name__)

if tagger is None:
    raise SystemExit("SANITY_FAIL: 全経路不可")

out = " ".join(w.surface for w in tagger("日本語の形態素解析をします"))
print("wakati:", out)
print("sentencepiece:", spm.__version__)
print("SANITY_OK")
