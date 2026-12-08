#!/usr/bin/env python3
"""本走(3B tokens)用コーパス準備 — T2暫定採用。

入力:
  /tmp/corpus_T2_raw.txt (Day-1で生成済みの整理済みコーパス 2.4GB)
  + data/raw/{fw2edu,ja_wiki,en,code} の parquet から追加サンプリング
出力:
  data/main_txt/train_00..19.txt, val.txt  (合計 約6.5GB ≈ 3.4B tokens@T2=1.9020)
  val は行ハッシュで 2% をホールドアウト（trainと重複しない）

使い方: python scripts/prepare_main_data.py
"""
import glob, hashlib, os, time
from pathlib import Path

import pyarrow.parquet as pq

PROJ = Path(__file__).resolve().parents[1]
RAW = PROJ / "data/raw"
OUT = PROJ / "data/main_txt"
SRC = Path("/tmp/corpus_T2_raw.txt")
TARGET_BYTES = 6_500_000_000
N_TRAIN_FILES = 20
VAL_MOD = 50  # 2% を val に
PROGRESS = Path("/tmp/main_data_progress.txt")

# 追加サンプリング上限(MB): 既存2.4GB + 約4.1GB = 約6.5GB
CAPS = [
    (f"{RAW}/fw2edu/sample_10BT/*.parquet", 1900, "fw2edu"),
    (f"{RAW}/ja_wiki/ja/ja_wiki/train-*.parquet", 700, "wiki"),
    (f"{RAW}/en/data/*/*.parquet", 1400, "en"),
    (f"{RAW}/code/code_stack/*.parquet", 120, "code"),
]


def key(line):
    return hashlib.blake2b(line[:300].encode("utf-8"), digest_size=16).digest()


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.txt"):
        old.unlink()

    names = [f"train_{i:02d}.txt" for i in range(N_TRAIN_FILES)] + ["val.txt"]
    handles = {n: open(OUT / n, "w", encoding="utf-8") for n in names}
    seen = set()
    ntrain = nval = nskip = 0
    btrain = bval = 0
    i = 0

    def put(line):
        nonlocal ntrain, nval, nskip, btrain, bval, i
        k = key(line)
        if k in seen:
            nskip += 1
            return
        seen.add(k)
        b = len(line.encode("utf-8")) + 1
        if k[0] % VAL_MOD == 0:
            handles["val.txt"].write(line + "\n")
            nval += 1
            bval += b
        else:
            handles[names[i % N_TRAIN_FILES]].write(line + "\n")
            ntrain += 1
            btrain += b
            i += 1
        if (ntrain + nval) % 20000 == 0:
            PROGRESS.write_text(f"lines={ntrain+nval:,} bytes={(btrain+bval)/1e9:.2f}GB "
                                f"dup_skip={nskip:,} elapsed={time.time()-t0:.0f}s stage=init\n")

    print(f"[1/2] 既存コーパス {SRC} を読み込み", flush=True)
    with open(SRC, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line:
                put(line)
            if btrain + bval >= TARGET_BYTES:
                break
    print(f"      既存分: train={ntrain:,} val={nval:,} {(btrain+bval)/1e9:.2f}GB "
          f"dup={nskip:,} ({time.time()-t0:.0f}s)", flush=True)

    print("[2/2] parquet 追加サンプリング", flush=True)
    for pattern, cap_mb, label in CAPS:
        if btrain + bval >= TARGET_BYTES:
            break
        got = 0.0
        files = sorted(f for f in glob.glob(pattern) if "/.cache/" not in f)
        print(f"      {label}: files={len(files)} cap={cap_mb}MB", flush=True)
        for f in files:
            if got >= cap_mb or btrain + bval >= TARGET_BYTES:
                break
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                col = pf.read_row_group(rg, columns=["text"]).column("text")
                for txt in col.to_pylist():
                    line = " ".join(txt.split())
                    if not line:
                        continue
                    before = btrain + bval
                    put(line)
                    got += (btrain + bval - before) / 1e6
                    if got >= cap_mb or btrain + bval >= TARGET_BYTES:
                        break
                if got >= cap_mb or btrain + bval >= TARGET_BYTES:
                    break
        print(f"      {label}: +{got:.0f}MB total={(btrain+bval)/1e9:.2f}GB "
              f"({time.time()-t0:.0f}s)", flush=True)

    for h in handles.values():
        h.close()

    est_tok = int((btrain / 1.9020))
    msg = (f"MAIN_DATA_DONE train_docs={ntrain:,} val_docs={nval:,} "
           f"train_GB={btrain/1e9:.2f} val_GB={bval/1e9:.2f} "
           f"est_train_tokens={est_tok:,} dup_skip={nskip:,} wall={time.time()-t0:.0f}s")
    print(msg, flush=True)
    PROGRESS.write_text(msg + "\n")


if __name__ == "__main__":
    main()
