#!/usr/bin/env python3
# 詰め: ①ミラーの記事idを実Wikipediaのpageidと突合（ID系は捏造困難） ②ミラーにcode subsetがあるか
import json, urllib.request


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "probe"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.loads(r.read())


print("== ① pageid突合 (ミラーmetaのidを実wikiのpageidとして引く) ==")
for pid, expect in [("5", "アンパサンド"), ("2", None), ("100", None)]:
    data = get(f"https://ja.wikipedia.org/w/api.php?action=query&pageids={pid}&format=json")
    pages = data["query"]["pages"]
    title = next(iter(pages.values())).get("title", "?")
    print(f"  pageid={pid} -> {title}" + (f"  (期待: {expect} {'✓' if expect == title else '✗'})" if expect else ""))

print("== ② chatblanc-ciel/llm-jp-corpus-v3 のトップレベル構成 ==")
tree = get("https://huggingface.co/api/datasets/chatblanc-ciel/llm-jp-corpus-v3/tree/main")
for x in tree:
    print(f"  {x['type']:4s} {x['path']}")
