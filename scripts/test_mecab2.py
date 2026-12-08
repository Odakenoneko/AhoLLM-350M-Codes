#!/usr/bin/env python3
import fugashi
try:
    t = fugashi.GenericTagger("-r /dev/null -d /var/lib/mecab/dic/ipadic-utf8")
    print("GENERIC_OK", [w.surface for w in t("テスト")])
except Exception as e:
    print("GENERIC_FAIL:", str(e)[:300])
