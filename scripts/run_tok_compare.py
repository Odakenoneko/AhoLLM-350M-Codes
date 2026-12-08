#!/usr/bin/env python3
"""T1/T2 トークナイザ判定用 8hラン（1GPU・同一トークン予算・同一ドキュメント）。

使い方:
  CUDA_VISIBLE_DEVICES=0 python scripts/run_tok_compare.py --tok t1 --tokens 500000000 --tag tok_t1_500m
  CUDA_VISIBLE_DEVICES=1 python scripts/run_tok_compare.py --tok t2 --tokens 500000000 --tag tok_t2_500m
"""
import argparse, math, os, time
from pathlib import Path

from litgpt.config import Config
from litgpt.args import TrainArgs, EvalArgs
from litgpt.data import TextFiles
import litgpt.pretrain as _pretrain
from litgpt.pretrain import setup

PROJ = Path(__file__).resolve().parents[1]

if os.environ.get("DISABLE_COMPILE") == "1":
    _pretrain.torch.compile = lambda model, *a, **k: model
    print("torch.compile: disabled", flush=True)
else:
    print("torch.compile: ENABLED", flush=True)
_pretrain.save_hyperparameters = lambda *a, **k: None


def _wsd_lr(learning_rate, it, warmup_iters, max_iters, min_lr):
    if warmup_iters and it < warmup_iters:
        return learning_rate * (it + 1) / warmup_iters
    decay_start = int(max_iters * 0.90)
    if it < decay_start:
        return learning_rate
    span = max(1, max_iters - decay_start)
    ratio = min(1.0, (it - decay_start) / span)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (learning_rate - min_lr)
_pretrain.get_lr = _wsd_lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", choices=["t1", "t2"], required=True)
    ap.add_argument("--tokens", type=int, default=500_000_000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--global-batch", type=int, default=64)
    ap.add_argument("--devices", type=int, default=1)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = Config(
        name="ja350m-mobilellm", block_size=2048, vocab_size=32768, padded_vocab_size=32768,
        n_layer=32, n_embd=960, n_head=15, n_query_groups=5, head_size=64,
        intermediate_size=2560, mlp_class_name="LLaMAMLP", norm_class_name="RMSNorm",
        norm_eps=1e-5, norm_qk=True, rope_base=10000, bias=False, attn_bias=False,
    )
    train = TrainArgs(
        save_interval=100, log_interval=50, global_batch_size=args.global_batch,
        micro_batch_size=args.micro, lr_warmup_steps=args.warmup, max_tokens=args.tokens,
        max_norm=1.0, min_lr=args.min_lr, max_seq_length=2048, tie_embeddings=True,
    )
    ev = EvalArgs(interval=500, max_iters=10, initial_validation=False, final_validation=True)
    data = TextFiles(train_data_path=PROJ / f"data/{args.tok}_arm", num_workers=2)
    optimizer = {
        "class_path": "torch.optim.AdamW",
        "init_args": {"lr": args.lr, "weight_decay": 0.1, "betas": [0.9, 0.95], "fused": True},
    }

    print(f"=== TOK_RUN START tok={args.tok} tokens={args.tokens:,} lr={args.lr} "
          f"tag={args.tag} devices={args.devices} ===", flush=True)
    t0 = time.time()
    setup(
        model_name="ja350m-mobilellm", model_config=cfg,
        out_dir=PROJ / f"out/{args.tag}", precision="bf16-true",
        data=data, train=train, eval=ev, optimizer=optimizer,
        devices=args.devices, tokenizer_dir=PROJ / f"tokenizer/litgpt_{args.tok.upper()}",
        logger_name="csv", seed=42, resume="auto" if args.resume else False,
    )
    print(f"=== TOK_RUN DONE tok={args.tok} wall={time.time()-t0:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
