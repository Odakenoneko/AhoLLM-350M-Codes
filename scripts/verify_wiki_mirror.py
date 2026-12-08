#!/usr/bin/env python3
"""chatblanc-ciel/llm-jp-corpus-v3 (ja_wiki) の真正性検証。
A) NII GitLabのLFSポインタ(oid/size)取得 — 本家の実文件大小の権威情報
B) ミラーparquetの行数・メタ構造
C) ミラー記事を実在Wikipedia(Wikimedia API)と突合（内容が本物か）
D) ミラーREADMEの出自記載
"""
import glob, json, random, re, urllib.request, urllib.parse
from pathlib import Path
import pyarrow.parquet as pq

RAW = str(Path(__file__).resolve().parent.parent / "data/raw")
GL = "https://gitlab.llm-jp.nii.ac.jp/api/v4/projects/datasets%2Fllm-jp-corpus-v3/repository/files"
PROJ = "chatblanc-ciel/llm-jp-corpus-v3"


def get(url, raw=False):
    req = urllib.request.Request(url, headers={"User-Agent": "probe"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return r.read() if raw else json.loads(r.read())


print("== A. NII本家のLFSポインタ (oid/size) ==")
total_nii = 0
for i in range(13):
    try:
        p = get(f"{GL}/ja%2Fja_wiki%2Ftrain_{i}.jsonl.gz/raw?ref=main", raw=True).decode()
        oid = re.search(r"oid sha256:(\w+)", p)
        size = int(re.search(r"size (\d+)", p).group(1))
        total_nii += size
        if i < 3:
            print(f"  train_{i}: {size/1e6:.0f}MB oid={oid.group(1)[:12]}...")
    except Exception as e:
        print(f"  train_{i}: 取得失敗 {str(e)[:50]}")
print(f"  NII本家合計(train_0..12): {total_nii/1e9:.2f}GB")

print("== B. ミラーparquetの中身 ==")
files = sorted(glob.glob(f"{RAW}/ja_wiki/ja/ja_wiki/train-*.parquet"))
rows, metas = 0, None
for f in files:
    pf = pq.ParquetFile(f)
    rows += pf.metadata.num_rows
    if metas is None:
        r0 = pf.read_row_group(0).slice(0, 1).to_pylist()[0]
        metas = r0.get("meta")
        print(f"  meta型={type(metas).__name__} keys/先頭={str(metas)[:200]}")
print(f"  ミラー行数合計: {rows:,}")

print("== C. Wikipedia実在突合 (5記事) ==")
random.seed(7)
docs = []
for f in random.sample(files, 3):
    pf = pq.ParquetFile(f)
    t = pf.read_row_group(0, columns=["text", "meta"]).to_pylist()
    docs.extend(t[:2])
ok = miss = 0
for d in docs:
    txt = (d["text"] or "").replace("\n", "")
    title = None
    try:
        m = json.loads(d["meta"]) if isinstance(d["meta"], str) else d["meta"]
        title = m.get("title") or m.get("id")
    except Exception:
        pass
    if not title:
        title = txt[:40]
    try:
        q = urllib.parse.urlencode({"action": "query", "titles": title, "prop": "extracts",
                                    "explaintext": 1, "format": "json"})
        data = get(f"https://ja.wikipedia.org/w/api.php?{q}")
        pages = data["query"]["pages"]
        ext = next(iter(pages.values())).get("extract", "")
        probe = txt[:40]
        hit = probe and (probe in ext or ext[:40] and ext[:40] in txt)
        print(f"  [{'MATCH' if hit else 'DIFF'}] {str(title)[:30]}")
        ok += bool(hit); miss += not hit
    except Exception as e:
        print(f"  [ERR ] {str(title)[:30]} {str(e)[:40]}")
print(f"  => MATCH {ok} / DIFF {miss}")

print("== D. ミラーREADME出自記載 ==")
try:
    readme = get(f"https://huggingface.co/datasets/{PROJ}/raw/main/README.md", raw=True).decode()[:600]
    print(readme)
except Exception as e:
    print("  README取得失敗:", str(e)[:60])
