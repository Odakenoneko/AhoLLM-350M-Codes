#!/usr/bin/env python3
"""Day-0 パイロット: 1/2GPU × 10M tokens で tok/s実測・ckpt保存を確認。

使い方: python scripts/run_pilot.py [--lr 1e-3] [--tokens 10000000] [--tag pilot] [--devices 2]
"""
import argparse, time
from pathlib import Path

from litgpt.config import Config
from litgpt.args import TrainArgs, EvalArgs
from litgpt.data import TextFiles
import litgpt.pretrain as _pretrain
from litgpt.pretrain import setup

PROJ = Path(__file__).resolve().parents[1]

# WSLでは triton の libcuda リンクが失敗するため、LitGPT内部の torch.compile を no-op 化。
# 速度は SDPA(flash/memory-efficient) で確保し、compile は後日環境が直ったら有効化。
import os
if os.environ.get("DISABLE_COMPILE") == "1":
    _pretrain.torch.compile = lambda model, *a, **k: model
    print("torch.compile: disabled (DISABLE_COMPILE=1)", flush=True)
else:
    if os.environ.get("COMPILE_MODE"):
        _orig_compile = _pretrain.torch.compile
        def _compile_with_mode(model, *a, **k):
            k["mode"] = os.environ["COMPILE_MODE"]
            return _orig_compile(model, *a, **k)
        _pretrain.torch.compile = _compile_with_mode
        print(f"torch.compile: ENABLED mode={os.environ['COMPILE_MODE']}", flush=True)
    else:
        print("torch.compile: ENABLED (default; python3-dev installed 2026-12-02)", flush=True)
# ckpt保存時の save_hyperparameters が sys.argv をパースして sys.exit するのも防ぐ
_pretrain.save_hyperparameters = lambda *a, **k: None
# 2GPUの既定はFSDP(HYBRID_SHARD)。小規模モデルではDDPの方が速い場合があるので比較用に切替可能にする
if os.environ.get("FORCE_DDP") == "1":
    # pretrain.py は FSDPStrategy(...) で生成し、後で isinstance(strategy, FSDPStrategy)
    # も呼ぶので、型としても振る舞いつつ Fabric には "ddp" を返すダミーが必要
    class _DummyFSDPStrategy:
        def __new__(cls, **kwargs):
            return "ddp"
    _pretrain.FSDPStrategy = _DummyFSDPStrategy
    print("strategy: DDP (forced via FORCE_DDP=1)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tokens", type=int, default=10_000_000)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--global-batch", type=int, default=64)
    ap.add_argument("--devices", type=int, default=1)
    args = ap.parse_args()

    cfg = Config(
        name="ja350m-mobilellm",
        block_size=2048,
        vocab_size=32768,
        padded_vocab_size=32768,
        n_layer=32,
        n_embd=960,
        n_head=15,
        n_query_groups=5,
        head_size=64,
        intermediate_size=2560,
        mlp_class_name="LLaMAMLP",
        norm_class_name="RMSNorm",
        norm_eps=1e-5,
        norm_qk=True,
        rope_base=10000,
        bias=False,
        attn_bias=False,
    )

    train = TrainArgs(
        save_interval=50,
        log_interval=1,
        global_batch_size=args.global_batch,
        micro_batch_size=args.micro,
        lr_warmup_steps=args.warmup,
        max_tokens=args.tokens,
        max_norm=1.0,
        min_lr=args.lr / 10,
        max_seq_length=2048,
        tie_embeddings=True,
    )
    ev = EvalArgs(interval=100, max_iters=10, initial_validation=False, final_validation=True)
    data = TextFiles(train_data_path=PROJ / "data/pilot_txt", num_workers=2)
    optimizer = {
        "class_path": "torch.optim.AdamW",
        "init_args": {"lr": args.lr, "weight_decay": 0.1, "betas": [0.9, 0.95], "fused": True},
    }

    # 注意: sys.argv を隠してはいけない。fabric.launch() が devices>1 のとき
    # sys.argv を使って自身を再起動するため、隠すと子プロセスがデフォルト引数で
    # 別ジョブを起動し、無限に入れ子になる（2026-12-02 実測）。
    # save_hyperparameters は上部で no-op 化済みなので argvパース問題は起きない。

    print(f"=== PILOT START lr={args.lr} tokens={args.tokens} tag={args.tag} devices={args.devices} ===", flush=True)
    t0 = time.time()
    setup(
        model_name="ja350m-mobilellm",
        model_config=cfg,
        out_dir=PROJ / f"out/{args.tag}",
        precision="bf16-true",
        data=data,
        train=train,
        eval=ev,
        optimizer=optimizer,
        devices=args.devices,
        tokenizer_dir=PROJ / "tokenizer/litgpt_T2",
        logger_name="csv",
        seed=42,
    )
    print(f"=== PILOT DONE wall={time.time()-t0:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
