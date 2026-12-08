#!/usr/bin/env python3
"""DataTrove入力用に train_XX.txt → jsonl.gz へ変換（idは本文sha1で安定）。

使い方: python scripts/prepare_dedup_input.py [limit_per_file]
  limit>0 はスモーク用小規模（input_smoke/）へ出力
"""
import gzip, hashlib, json, sys, time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
SRC = PROJ / "data/main_txt"
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OUT = PROJ / ("data/datatrove/input_smoke" if limit > 0 else "data/datatrove/input")
OUT.mkdir(parents=True, exist_ok=True)

t0 = time.time()
n = nb = 0
for src in sorted(SRC.glob("train_*.txt")):
    dst = OUT / (src.stem + ".jsonl.gz")
    with open(src, encoding="utf-8") as fi, gzip.open(dst, "wt", encoding="utf-8", compresslevel=1) as fo:
        count = 0
        for line in fi:
            line = line.rstrip("\n")
            if not line:
                continue
            if 100 > len(line) or len(line) > 100000:  # 品質フィルタ（計算前に軽く除く）
                continue
            doc_id = hashlib.sha1(line.encode("utf-8")).hexdigest()
            fo.write(json.dumps({"text": line, "id": doc_id}, ensure_ascii=False) + "\n")
            n += 1; nb += len(line.encode("utf-8")); count += 1
            if limit > 0 and count >= limit:
                break
    print(f"{src.name} -> {dst.name}: {count:,} docs ({time.time()-t0:.0f}s)", flush=True)
    if limit > 0 and n >= limit * 2:
        break
print(f"DEDUP_INPUT_DONE docs={n:,} bytes={nb/1e9:.2f}GB wall={time.time()-t0:.0f}s out={OUT}", flush=True)
