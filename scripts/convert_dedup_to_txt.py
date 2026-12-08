#!/usr/bin/env python3
"""DataTroveの重複排除結果を LitGPT TextFiles 用train.txtへ変換。

入力: data/datatrove/out/dedup*.gz (jsonl gzip)
出力: data/main_txt_dedup/train_00..19.txt + val.txt（valは元のものをコピー）
"""
import glob, gzip, json, shutil, time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "data/main_txt_dedup"
OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.glob("train_*.txt"):
    old.unlink()
val_src = PROJ / "data/main_txt/val.txt"
if not (OUT / "val.txt").exists():
    shutil.copy2(val_src, OUT / "val.txt")

files = sorted(glob.glob(str(PROJ / "data/datatrove/out/dedup*.gz")))
print(f"input files: {len(files)}", flush=True)
N = 20
handles = [open(OUT / f"train_{i:02d}.txt", "w", encoding="utf-8") for i in range(N)]
t0 = time.time()
n = nb = nbad = 0
for f in files:
    op = gzip.open if f.endswith(".gz") else open
    with op(f, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                text = json.loads(line)["text"]
            except (ValueError, KeyError):
                nbad += 1
                continue
            handles[n % N].write(text + "\n")
            nb += len(text.encode("utf-8")) + 1
            n += 1
    print(f"  {Path(f).name}: total={n:,} {(time.time()-t0):.0f}s", flush=True)
for h in handles:
    h.close()
print(f"DEDUP_TXT_DONE docs={n:,} bad_lines={nbad:,} bytes={nb/1e9:.2f}GB "
      f"est_tokens@T2={nb/1.9020/1e9:.3f}B wall={time.time()-t0:.0f}s out={OUT}", flush=True)
