#!/usr/bin/env python3
"""T1/T2 8h判定用のアーム別データを作成（同一ドキュメント）。

- T2 arm: data/main_txt から先頭 N_DOCS 行をそのままコピー
- T1 arm: 同じ行を MeCab(IPAdic) で分かち書き（03_train_tokenizers.py の waki_line を再利用）
- val は両アームで同一ドキュメント（T1は分かち書き）

使い方: python scripts/prepare_tok_arm.py
"""
import importlib.util, shutil, time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
SRC = PROJ / "data/main_txt"
N_DOCS = 200_000
PROGRESS = Path("/tmp/t1_arm_progress.txt")


def main():
    t0 = time.time()
    # 04_train_tokenizers.py は数字始まりなので importlib で読み込む（実働済みの waki_line を使う）
    spec = importlib.util.spec_from_file_location("tok03", PROJ / "scripts/03_train_tokenizers.py")
    tok03 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tok03)
    import fugashi
    tok03._taggers["t"] = fugashi.GenericTagger("-r /dev/null -d /var/lib/mecab/dic/ipadic-utf8")
    print("[0/3] MeCab tagger 初期化完了", flush=True)

    arms = {}
    for arm in ("t1_arm", "t2_arm"):
        d = PROJ / "data" / arm
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.txt"):
            old.unlink()
        arms[arm] = d

    # 同一ドキュメントを両アームへ
    lines = []
    for name in ("train_00.txt", "train_01.txt", "train_02.txt", "train_03.txt"):
        with open(SRC / name, encoding="utf-8") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if line:
                    lines.append(line)
                if len(lines) >= N_DOCS:
                    break
        if len(lines) >= N_DOCS:
            break
    print(f"[1/3] .train docs={len(lines):,} "
          f"({sum(len(x.encode('utf-8')) for x in lines)/1e6:.0f}MB)", flush=True)

    with open(arms["t1_arm"] / "train_00.txt", "w", encoding="utf-8") as f1, \
         open(arms["t2_arm"] / "train_00.txt", "w", encoding="utf-8") as f2:
        for n, line in enumerate(lines):
            w = tok03.waki_line(line)  # MeCab分かち書き（長行・不正文字対策済み）
            f1.write(w + "\n")
            f2.write(line + "\n")
            if (n + 1) % 10000 == 0:
                PROGRESS.write_text(f"train={n+1:,}/{len(lines):,} elapsed={time.time()-t0:.0f}s\n")
                print(f"      train {n+1:,}/{len(lines):,} ({time.time()-t0:.0f}s)", flush=True)

    print("[2/3] val を分かち書き", flush=True)
    nval = 0
    with open(SRC / "val.txt", encoding="utf-8") as fh, \
         open(arms["t1_arm"] / "val.txt", "w", encoding="utf-8") as f1, \
         open(arms["t2_arm"] / "val.txt", "w", encoding="utf-8") as f2:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            f1.write(tok03.waki_line(line) + "\n")
            f2.write(line + "\n")
            nval += 1
    PROGRESS.write_text(f"VAL_DONE train={len(lines):,} val={nval:,} elapsed={time.time()-t0:.0f}s\n")
    print(f"tok_arm: train={len(lines):,} val={nval:,} wall={time.time()-t0:.0f}s", flush=True)
    for arm, d in arms.items():
        print(f"  {arm}: train={(d/'train_00.txt').stat().st_size/1e6:.0f}MB "
              f"val={(d/'val.txt').stat().st_size/1e6:.0f}MB", flush=True)
    print("TOK_ARM_DONE", flush=True)


if __name__ == "__main__":
    main()
