#!/usr/bin/env python3
"""本走ログから val loss 曲線を抽出し bpb に換算して保存。"""
import math, re
from pathlib import Path

P = Path(__file__).resolve().parents[1]
LOG = P / "logs/main_3b_v3.log"
BPT = 4.5199  # T2 bytes/token（2026-12-07再計算・decision_8h.mdと共通。旧0.8965はbytes打ち切りバグ）
OUT = P / "out/main_3b_t2/eval_summary.md"

rows = []
for line in LOG.open(encoding="utf-8", errors="ignore"):
    m = re.search(r"step (\d+).*val:\s*([0-9]+\.[0-9]+)", line)
    if m:
        rows.append((int(m.group(1)), float(m.group(2))))

# ログは評価後に全イテレーション行へ同じvalを繰り返すので、値が変わった点だけ残す
uniq = []
for s, v in rows:
    if not uniq or v != uniq[-1][1]:
        uniq.append((s, v))
rows = uniq
lines = ["# 本走 val loss / bpb 曲線", "",
         f"BPT(T2)={BPT} bpb = loss/(BPT×ln2)", "",
         "| step | val loss | bpb |", "|---|---|---|"]
for s, v in rows:
    lines.append(f"| {s:,} | {v:.4f} | {v/(BPT*math.log(2)):.4f} |")
if rows:
    lines += ["", f"最終: step={rows[-1][0]:,} val_loss={rows[-1][1]:.4f} "
                  f"bpb={rows[-1][1]/(BPT*math.log(2)):.4f}"]
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"eval points={len(rows)} final={rows[-1] if rows else None} -> {OUT}")
