#!/usr/bin/env python3
"""本走: 350M日本語LLM 3B tokens・2GPU(FSDP)・peak LR 2e-3・WSD。

使い方:
  python scripts/run_main.py                          # 3B tokens, out/main_3b_t2
  python scripts/run_main.py --tokens 100000000       # 短い確認走
  python scripts/run_main.py --resume                 # 最新ckptから再開

設計書§3/§4 + Day-2 LRスキャン(peak 2e-3)を反映。
"""
import argparse, math, os, time
from pathlib import Path

from litgpt.config import Config
from litgpt.args import TrainArgs, EvalArgs
from litgpt.data import TextFiles
import litgpt.pretrain as _pretrain
from litgpt.pretrain import setup

PROJ = Path(__file__).resolve().parents[1]

# --- WSL回避策 ---
# 1) triton/gcc は python3-dev 導入で解決済み(2026-12-02) → compile 既定ON
if os.environ.get("DISABLE_COMPILE") == "1":
    _pretrain.torch.compile = lambda model, *a, **k: model
    print("torch.compile: disabled (DISABLE_COMPILE=1)", flush=True)
else:
    print("torch.compile: ENABLED", flush=True)
# 2) ckpt保存時の sys.argv パース問題を防ぐ（Fabricのrelaunch用argvは残す）
_pretrain.save_hyperparameters = lambda *a, **k: None
# 3) WSD: warmup → peak維持(90%) → cosine decay(10%)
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
    ap.add_argument("--tokens", type=int, default=3_000_000_000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--global-batch", type=int, default=64)
    ap.add_argument("--devices", type=int, default=2)
    # 実測 1 step ≒8.65s（2M tokens=15.3 steps/132s）→ 200 steps ≒29分。
    # 3B=約22,900 steps→約115 ckpt×2GB≒230GB（493GB空きなら余裕、100 stepsだと≒460GBで不足）
    ap.add_argument("--save-interval", type=int, default=200)
    ap.add_argument("--eval-interval", type=int, default=1000)
    ap.add_argument("--tag", default="main_3b_t2")
    ap.add_argument("--resume", action="store_true")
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
        save_interval=args.save_interval,
        log_interval=10,
        global_batch_size=args.global_batch,
        micro_batch_size=args.micro,
        lr_warmup_steps=args.warmup,
        max_tokens=args.tokens,
        max_norm=1.0,
        min_lr=args.min_lr,
        max_seq_length=2048,
        tie_embeddings=True,
    )
    ev = EvalArgs(interval=args.eval_interval, max_iters=10, initial_validation=False, final_validation=True)
    # Day 1: DataTrove MinHash重複排除済みコーパスを本走で使用（元データは data/main_txt に残す）
    data = TextFiles(train_data_path=PROJ / "data/main_txt_dedup", num_workers=2)
    optimizer = {
        "class_path": "torch.optim.AdamW",
        "init_args": {"lr": args.lr, "weight_decay": 0.1, "betas": [0.9, 0.95], "fused": True},
    }

    print(f"=== MAIN START tokens={args.tokens:,} lr={args.lr} min_lr={args.min_lr} "
          f"warmup={args.warmup} devices={args.devices} micro={args.micro} global={args.global_batch} "
          f"tag={args.tag} resume={args.resume} ===", flush=True)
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
        # resume=True は ckpt 無しだと FileNotFoundError。autoなら無ければ step0 から開始
        resume="auto" if args.resume else False,
    )
    print(f"=== MAIN DONE wall={time.time()-t0:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
