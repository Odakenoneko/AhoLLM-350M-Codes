#!/usr/bin/env python3
"""DataTrove MinHash重複排除 + 品質フィルタ（日本語2文字ビュー）。

使い方: python scripts/run_datatrove_dedup.py [smoke]
  smoke: input_smoke を使い 1タスクだけ実行（配線確認）

4段階: signature → buckets → cluster → filter(+writer)
※forkserver起動なので main() ガードが必须（無いと無限再起動）。
"""
import os, sys, time
from pathlib import Path

from datatrove.executor.local import LocalPipelineExecutor
from datatrove.pipeline.dedup import (
    MinhashConfig, MinhashDedupSignature, MinhashDedupBuckets,
    MinhashDedupCluster, MinhashDedupFilter,
)
from datatrove.pipeline.filters import LambdaFilter
from datatrove.pipeline.readers import JsonlReader
from datatrove.pipeline.writers import JsonlWriter
from datatrove.utils.word_tokenizers import WordTokenizer


class SpaceTokenizer(WordTokenizer):
    """adapterで2文字ずつ空白を入れたテキストを空白トークンに分割（spacy不要）。"""
    def word_tokenize(self, text):
        return text.split()

    def sent_tokenize(self, text):
        return [text]

    def span_tokenize(self, text):
        return [(0, len(text))]


def jp_adapter(reader, data, path, id_in_file):
    """日本語を2文字ずつ空白区切りにして word tokenizer に載せる（元textは変更しない）。"""
    t = data.get("text", "")
    data["text"] = " ".join(t[i:i + 2] for i in range(0, len(t), 2))
    return data


def quality(doc):
    return 100 <= len(doc.text) <= 100000


def main():
    PROJ = Path(__file__).resolve().parents[1]
    BASE = PROJ / "data/datatrove"
    smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
    IN = BASE / ("input_smoke" if smoke else "input")
    WORK = BASE / ("work_smoke" if smoke else "work")
    OUT = BASE / ("out_smoke" if smoke else "out")
    for d in (WORK / "sigs", WORK / "buckets", WORK / "clusters", WORK / "logs", OUT, WORK / "excluded"):
        d.mkdir(parents=True, exist_ok=True)

    cfg = MinhashConfig(n_grams=5, num_buckets=14, hashes_per_bucket=8)
    workers = 4 if smoke else 16
    # MinhashDedupBuckets は tasks が num_buckets(14) で割り切れる必要がある
    tasks = 14
    t0 = time.time()

    sig = LocalPipelineExecutor(
        pipeline=[JsonlReader(str(IN), adapter=jp_adapter),
                  MinhashDedupSignature(str(WORK / "sigs"), cfg, language=SpaceTokenizer())],
        tasks=tasks, workers=workers, logging_dir=str(WORK / "logs/sig"), skip_completed=True,
    )
    buckets = LocalPipelineExecutor(
        pipeline=[MinhashDedupBuckets(str(WORK / "sigs"), str(WORK / "buckets"), config=cfg)],
        tasks=tasks, workers=workers, logging_dir=str(WORK / "logs/buckets"), depends=sig, skip_completed=True,
    )
    cluster = LocalPipelineExecutor(
        pipeline=[MinhashDedupCluster(str(WORK / "buckets"), str(WORK / "clusters"), config=cfg)],
        tasks=1, workers=workers, logging_dir=str(WORK / "logs/cluster"), depends=buckets, skip_completed=True,
    )
    flt = LocalPipelineExecutor(
        pipeline=[
            JsonlReader(str(IN)),
            LambdaFilter(quality),
            MinhashDedupFilter(str(WORK / "clusters"), exclusion_writer=JsonlWriter(str(WORK / "excluded"))),
            JsonlWriter(str(OUT), output_filename="dedup_${rank}.jsonl", compression="gzip"),
        ],
        tasks=tasks, workers=workers, logging_dir=str(WORK / "logs/filter"), depends=cluster, skip_completed=False,
    )
    print(f"DATASTROVE start smoke={smoke} tasks={tasks} workers={workers} cfg={cfg}", flush=True)
    flt.run()
    print(f"DATASTROVE_DONE wall={time.time()-t0:.0f}s out={OUT}", flush=True)


if __name__ == "__main__":
    main()
