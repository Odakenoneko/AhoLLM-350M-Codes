#!/usr/bin/env python3
"""T1/T2 判定の再計算（2026-12-07訂正版）。

旧版のバグ: bytes は30MBで打ち切っていたのに tokens はval全量で数えており、
bytes/token が約1/5になっていた（bpb絶対値が約5倍に過大）。相対判定は不変だった。
本版は元のvalテキスト全量から bytes と tokens の両方を取り直す。

bpb = val_loss[nats/token] / (bytes/token × ln2)
出力: tokenizer/decision_8h.md
"""
import hashlib, importlib.util, math, re
from pathlib import Path
import sentencepiece as spm

PROJ = Path(__file__).resolve().parents[1]
VAL_RAW = PROJ / "data/main_txt/val.txt"


def final_val_loss(logs):
    vals = []
    for p in logs:
        for line in p.open(encoding="utf-8", errors="ignore"):
            m = re.search(r"val:\s*([0-9]+\.[0-9]+)", line)
            if m:
                vals.append(float(m.group(1)))
    return vals[-1] if vals else None


def main():
    lines = []
    with open(VAL_RAW, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line:
                lines.append(line)
    nb = sum(len(x.encode("utf-8")) for x in lines)
    print(f"val lines={len(lines):,} bytes={nb:,} sha256={hashlib.sha256(VAL_RAW.read_bytes()).hexdigest()[:12]}...")

    # T2 tokens（原本valをそのまま）
    sp2 = spm.SentencePieceProcessor(model_file=str(PROJ / "tokenizer/litgpt_T2/tokenizer.model"))
    nt2 = sum(len(sp2.encode(x, out_type=str)) + 2 for x in lines)

    # T1 tokens（同docsをMeCabで分かち書きしてからT1でencode）
    spec = importlib.util.spec_from_file_location("tok03", PROJ / "scripts/03_train_tokenizers.py")
    tok03 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tok03)
    import fugashi
    tok03._taggers["t"] = fugashi.GenericTagger("-r /dev/null -d /var/lib/mecab/dic/ipadic-utf8")
    sp1 = spm.SentencePieceProcessor(model_file=str(PROJ / "tokenizer/litgpt_T1/tokenizer.model"))
    nt1 = 0
    for i, x in enumerate(lines):
        nt1 += len(sp1.encode(tok03.waki_line(x), out_type=str)) + 2
        if (i + 1) % 10000 == 0:
            print(f"  T1 tokenize {i+1:,}/{len(lines):,}", flush=True)

    rows = []
    for arm, nt in (("t1", nt1), ("t2", nt2)):
        logs = sorted(PROJ.glob(f"logs/tok_{arm}*.log"), key=lambda p: p.stat().st_mtime)
        loss = final_val_loss(logs)
        bpt = nb / nt
        bpb = loss / (bpt * math.log(2)) if loss else None
        rows.append((arm, loss, nt, bpt, bpb, logs[-1].name if logs else "-"))
        print(f"{arm}: val_loss={loss} tokens={nt:,} bytes={nb:,} bytes/token={bpt:.4f} bpb={bpb:.5f}")

    main_loss = final_val_loss([PROJ / "logs/main_3b_v3.log"])
    bpb_main = main_loss / ((nb / nt2) * math.log(2)) if main_loss else None
    if bpb_main:
        print(f"main 3B final: val_loss={main_loss} bpb={bpb_main:.4f}")

    win = min((r for r in rows if r[4] is not None), key=lambda r: r[4])
    out = [
        "# T1/T2 8h run 判定（設計書§3）【2026-12-07再計算版】", "",
        f"共通の元valテキスト: {nb:,} bytes / {len(lines):,} docs。bpb = val_loss / (bytes/token × ln2)。",
        "※初版はbytesを30MBで打ち切っており絶対値が約5倍に過大だった（bytes/token=0.896等）。相対判定は不変。",
        f"最終ログ: {rows[0][5]} / {rows[1][5]}", "",
        "| アーム | val loss (nats/tok) | val tokens | bytes/token | **bpb** |",
        "|---|---|---|---|---|",
    ]
    for arm, loss, nt, bpt, bpb, _ in rows:
        out.append(f"| {arm.upper()} ({'分かち書き' if arm=='t1' else '生'}) | {loss} | {nt:,} | {bpt:.4f} | **{bpb:.5f}** |")
    out += ["", f"**判定: {win[0].upper()} を採用（bpb={win[4]:.5f}）**",
            "※T1は分かち書きでトークン数が増える分、同じ元テキストに対するbpbで正規化して比較。"]
    if bpb_main:
        out += ["", f"参考: 3B本走モデル（T2確定版）の最終 val loss {main_loss} に対する bpb = **{bpb_main:.4f}**"]
    path = PROJ / "tokenizer/decision_8h.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
