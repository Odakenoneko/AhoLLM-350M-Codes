#!/usr/bin/env python3
"""Day-1 トークナイザ学習 (設計書§3) — T1(MeCab事前分割) vs T2(生) 比較.

使い方:
  python 03_train_tokenizers.py --smoke          # 迷你 (~250MB, 動作確認済み 2026-12-01)
  python 03_train_tokenizers.py --full           # 設計準拠 (日1.5GB+英0.8GB+code0.2GB)
  --ja-mb/--wiki-mb/--en-mb/--code-mb/--outdir   # 個別上書き (リハ用)

前提: data/raw/{fw2edu,ja_wiki,en} + codeは data/raw/code/code_stack に >=2シャード必要
      （run_full_day1.sh が自動DLする）
"""
import argparse, glob, os, random, re, time
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq

RAW = str(Path(__file__).resolve().parent.parent / "data/raw")
PROJ = str(Path(__file__).resolve().parent.parent)
VOCAB = 32768
JA_RE = re.compile(r"[぀-ゟ゠-ヿ]")


def sample_lines(cap_mb, sources):
    """sources=[(glob, label)]. 1文書1行のテキストを cap_mb まで順次読む。"""
    out, got = [], 0.0
    for g, label in sources:
        for f in sorted(glob.glob(g)):
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                col = pf.read_row_group(rg, columns=["text"]).column("text")
                for txt in col.to_pylist():
                    line = " ".join(txt.split())  # 内部改行→空白 (学習時は1文書1行)
                    if not line:
                        continue
                    out.append((label, line))
                    got += len(line.encode("utf-8")) / 1e6
                    if got >= cap_mb:
                        return out
    return out


def waki_line(line):
    """T1用: 日本語行のみfugashi(IPAdic)で分かち書き。非日本語行(code/en含む)はそのまま。

    2026-12-01: フル実行で450k/465k地点の長行文でSegmentation faultが出たため、
    ①サロゲート/制御文字除去 ②文境界での8000文字分割 ③超長文のハード分割 を实施。
    """
    if not JA_RE.search(line):
        return line
    tagger = _taggers["t"]  # main() のサンプリング前に生成済み（clean state）

    # ① 不正コードポイント除去（MeCabのメモリ破壊要因になり得る）
    if any(0xD800 <= ord(ch) <= 0xDFFF or ord(ch) < 32 for ch in line[:100000]):
        line = "".join(ch for ch in line if not (0xD800 <= ord(ch) <= 0xDFFF) and ord(ch) >= 32)

    MAXC = 8000
    if len(line) <= MAXC:
        return " ".join(t.surface for t in tagger(line))

    # ②③ 文境界 → 必要ならハード分割
    chunks, cur, n = [], [], 0
    for sent in re.split(r"(?<=[。！？!?])", line):
        while len(sent) > MAXC:  # 1文が超長い場合のハード分割
            if cur:
                chunks.append("".join(cur)); cur, n = [], 0
            chunks.append(sent[:MAXC]); sent = sent[MAXC:]
        if n + len(sent) > MAXC and cur:
            chunks.append("".join(cur)); cur, n = [], 0
        cur.append(sent); n += len(sent)
    if cur:
        chunks.append("".join(cur))
    return " ".join(t.surface for c in chunks for t in tagger(c))


_taggers = {}


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    ap.add_argument("--ja-mb", type=int)
    ap.add_argument("--wiki-mb", type=int)
    ap.add_argument("--en-mb", type=int)
    ap.add_argument("--code-mb", type=int)
    ap.add_argument("--outdir")
    args = ap.parse_args()

    if args.full:  # 設計§3準拠: 日本語1.5GB(fw2edu+wiki) + 英語0.8GB + code0.2GB
        caps = dict(ja=1100, wiki=400, en=800, code=200, eval_docs=10000)
    else:          # smoke既定 (2026-12-01 実走済み・134秒)
        caps = dict(ja=120, wiki=40, en=60, code=30, eval_docs=3000)
    for k in ("ja", "wiki", "en", "code"):
        v = getattr(args, f"{k}_mb")
        if v is not None:
            caps[k] = v
    outdir = args.outdir or f"{PROJ}/tokenizer"

    # MeCab tagger を最初に生成: 大量parquet読込後に作ると libmecab の辞書mmapが
    # detached実行で失敗する（2026-12-01実例）ため、クリーンな状態で先に確保する
    import fugashi
    _taggers["t"] = fugashi.GenericTagger("-r /dev/null -d /var/lib/mecab/dic/ipadic-utf8")
    print("[0/5] MeCab初期化完了", flush=True)

    t0 = time.time()
    print(f"[1/5] サンプリング {caps} ...", flush=True)
    ja_docs = sample_lines(caps["ja"], [(f"{RAW}/fw2edu/sample_10BT/*.parquet", "fw2edu")])
    wiki_docs = sample_lines(caps["wiki"], [(f"{RAW}/ja_wiki/ja/ja_wiki/train-*.parquet", "wiki")])
    en_docs = sample_lines(caps["en"], [(f"{RAW}/en/data/*/*.parquet", "en")])
    code_docs = sample_lines(caps["code"], [(f"{RAW}/code/code_stack/*.parquet", "code")])
    if len(code_docs) < 100:
        print(f"      ⚠ code docs={len(code_docs)} — data/raw/code/code_stack にシャード不足。"
              f"run_full_day1.sh のDLセクションを見ること", flush=True)
    corpus = ja_docs + wiki_docs + en_docs + code_docs
    print(f"      docs={len(corpus)} (ja={len(ja_docs)}, wiki={len(wiki_docs)}, "
          f"en={len(en_docs)}, code={len(code_docs)})  {time.time()-t0:.0f}s", flush=True)

    random.seed(42)
    eval_ja = [d for _, d in random.sample(ja_docs + wiki_docs, min(caps["eval_docs"], len(ja_docs) + len(wiki_docs)))]

    print("[2/5] T1: MeCab(fugashi/IPAdic) 事前分割 (serial) ...", flush=True)
    # serial方式: 465k行はmultiprocessingのforkでは不安定（MemoryError/pickle破損）で
    # 2026-12-01に判明。MeCabはCPU速いので serial + バッチ100k/5k表示で十分。
    t1 = time.time()
    lines_for_waki = [d for _, d in corpus]
    ja_lines_waki = []
    for idx, line in enumerate(lines_for_waki):
        ja_lines_waki.append(waki_line(line))
        if (idx + 1) % 1000 == 0:
            with open("/tmp/day1_t1_progress.txt", "w") as fh:
                fh.write(str(idx + 1))
        if (idx + 1) % 50000 == 0:
            print(f"      分割 {idx+1}/{len(lines_for_waki)} ({time.time()-t1:.0f}s)", flush=True)
    print(f"      完了 {time.time()-t1:.0f}s", flush=True)

    import sentencepiece as spm
    base_opts = dict(vocab_size=VOCAB, model_type="unigram", character_coverage=0.9995,
                     split_digits=True, byte_fallback=True, normalization_rule_name="identity")

    os.makedirs(outdir, exist_ok=True)
    for arm, lines in [("T1_mecab", ja_lines_waki), ("T2_raw", [d for _, d in corpus])]:
        txt = f"/tmp/corpus_{arm}.txt"
        with open(txt, "w") as fh:
            fh.write("\n".join(lines))
        print(f"[3/5] SentencePiece学習 {arm} ({os.path.getsize(txt)/1e6:.0f}MB)...", flush=True)
        t2 = time.time()
        spm.SentencePieceTrainer.train(input=txt, model_prefix=f"{outdir}/{arm}", num_threads=8, **base_opts)
        print(f"      {arm} 完了 {time.time()-t2:.0f}s", flush=True)

    print("[4/5] 圧縮率・健全性比較...", flush=True)
    dirty = re.compile(r"[\ufffd\u0000-\u001f]")
    rows = []
    for arm in ("T1_mecab", "T2_raw"):
        sp = spm.SentencePieceProcessor(model_file=f"{outdir}/{arm}.model")
        ntok = nchar = nunk = ndirty = 0
        for line in eval_ja:
            toks = sp.encode(line, out_type=str)
            ntok += len(toks); nchar += len(line)
            nunk += sum(t == "<unk>" for t in toks)
            ndirty += sum(bool(dirty.search(t)) for t in toks)
        rows.append((arm, nchar / max(ntok, 1), nunk / max(ntok, 1) * 100, ndirty / max(ntok, 1) * 100))

    print("[5/5] 結果:", flush=True)
    mode_name = "full" if args.full else "smoke/custom"
    rpt = ["# トークナイザ比較 (設計書§3 T1 vs T2)", "",
           f"生成: {time.strftime('%F %T')} | mode={mode_name} | caps={caps}", "",
           "| アーム | 圧縮率(文字/token) | unk率% | 汚いトークン% |", "|---|---|---|---|"]
    for arm, cr, ur, dr in rows:
        rpt.append(f"| {arm} | **{cr:.4f}** | {ur:.3f} | {dr:.3f} |")
        print(f"  {arm}: 圧縮率={cr:.4f} unk={ur:.3f}% dirty={dr:.3f}%", flush=True)
    rpt.append("")
    winner = max(rows, key=lambda r: r[1])[0]
    rpt.append(f"圧縮率優位: **{winner}** ※本決定は8h runのval bpb込みで設計§3準守（圧縮率だけで決めない）")
    with open(f"{outdir}/comparison.md", "w") as fh:
        fh.write("\n".join(rpt) + "\n")
    print(f"→ {outdir}/comparison.md  TOTAL={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
