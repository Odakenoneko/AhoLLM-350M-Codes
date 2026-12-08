#!/usr/bin/env python3
"""SFTデータを prompt/answer のJSONLへ整形（両アーム共通形式）。

入力:
  data/sft_raw/pilot10k.jsonl   (messages: user/assistant)
  data/sft_raw/magpie132k.jsonl (conversations: user/assistant)
出力:
  data/sft_pilot/{train,val}.jsonl
  data/sft_main/{train,val}.jsonl
  各行 = {"prompt": "### ユーザー:\n...\n### アシスタント:\n", "answer": "..."}
  ※lossはanswerトークンのみ（＋EOS）。マーカーはプレーンテキストなので埋め込みresize不要。
"""
import json, random
from pathlib import Path

P = Path(__file__).resolve().parents[1]
SRC = P / "data/sft_raw"
USER_MARK = "### ユーザー:\n"
ASST_MARK = "### アシスタント:\n"


def convert(src, dst, key):
    rows = []
    with open(src, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            conv = d.get(key) or []
            pairs = [(m["content"], conv[i + 1]["content"])
                     for i, m in enumerate(conv[:-1])
                     if m.get("role") == "user" and conv[i + 1].get("role") == "assistant"]
            if not pairs:
                continue
            user, ans = pairs[0]
            if not (5 <= len(user) <= 2000 and 20 <= len(ans) <= 8000):
                continue
            if (len(user) + len(ans)) / 1.9020 > 1800:  # T2換算で2048トークン以内
                continue
            rows.append({"prompt": USER_MARK + user.strip() + "\n" + ASST_MARK,
                         "answer": ans.strip()})
    random.Random(42).shuffle(rows)
    nval = max(1, int(len(rows) * 0.05))
    val, train = rows[:nval], rows[nval:]
    dst.mkdir(parents=True, exist_ok=True)
    for name, data in (("train", train), ("val", val)):
        with open(dst / f"{name}.jsonl", "w", encoding="utf-8") as fo:
            for r in data:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    est = sum((len(r["prompt"]) + len(r["answer"])) / 1.9020 for r in train)
    print(f"{src.name} -> {dst.name}: train={len(train):,} val={len(val):,} "
          f"est_tokens={est/1e6:.1f}M", flush=True)


def main():
    convert(SRC / "pilot10k.jsonl", P / "data/sft_pilot", "messages")
    convert(SRC / "magpie132k.jsonl", P / "data/sft_main", "conversations")


if __name__ == "__main__":
    main()
