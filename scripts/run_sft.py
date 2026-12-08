#!/usr/bin/env python3
"""SFT（アシスタント部分のみにloss）— 1GPU・fp32重み+bf16 autocast。

使い方:
  python scripts/run_sft.py --data sft_pilot --tag sft_pilot --epochs 1 --lr 2e-5
  python scripts/run_sft.py --data sft_main --tag sft_main --epochs 2 --lr 2e-5
"""
import argparse, json, math, random, shutil, time
from pathlib import Path

import torch
import torch.nn.functional as F
import sentencepiece as spm
from litgpt.config import Config
from litgpt.model import GPT

P = Path(__file__).resolve().parents[1]


def build_cfg():
    return Config(
        name="ja350m-mobilellm", block_size=2048, vocab_size=32768, padded_vocab_size=32768,
        n_layer=32, n_embd=960, n_head=15, n_query_groups=5, head_size=64,
        intermediate_size=2560, mlp_class_name="LLaMAMLP", norm_class_name="RMSNorm",
        norm_eps=1e-5, norm_qk=True, norm_qk_type="default", rope_base=10000,
        bias=False, attn_bias=False,
    )


def load_rows(path, sp, max_len=2048):
    rows = []
    skipped = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            pi = [sp.bos_id()] + sp.encode(d["prompt"], out_type=int)
            ai = sp.encode(d["answer"], out_type=int) + [sp.eos_id()]
            if len(pi) + len(ai) > max_len:
                skipped += 1
                continue
            rows.append((pi, ai))
    return rows, skipped


def collate(batch):
    m = max(len(p) + len(a) for p, a in batch)
    x = torch.full((len(batch), m), 0, dtype=torch.long)
    t = torch.full((len(batch), m), -100, dtype=torch.long)
    for i, (p, a) in enumerate(batch):
        ids = p + a
        x[i, :len(ids)] = torch.tensor(ids)
        t[i, len(p):len(ids)] = torch.tensor(a)  # prompt側は-100のまま
    return x, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["sft_pilot", "sft_main"], default="sft_pilot")
    ap.add_argument("--tag", default="sft_pilot")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=-1)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sp = spm.SentencePieceProcessor(model_file=str(P / "tokenizer/litgpt_T2/tokenizer.model"))
    tr, sk = load_rows(P / f"data/{args.data}/train.jsonl", sp)
    va, _ = load_rows(P / f"data/{args.data}/val.jsonl", sp)
    print(f"DATA {args.data}: train={len(tr):,} val={len(va):,} skipped={sk}", flush=True)

    cfg = build_cfg()
    model = GPT(cfg).to(dev)  # fp32重み
    raw = torch.load(P / "out/main_3b_t2/final/lit_model.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(raw["model"])
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    total_steps = math.ceil(len(tr) / (args.micro * args.accum)) * args.epochs
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        r = (step - args.warmup) / max(1, total_steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, r))))

    out = P / f"out/{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"=== SFT START tag={args.tag} lr={args.lr} epochs={args.epochs} "
          f"steps={total_steps} devices=1 ===", flush=True)
    t0 = time.time()
    gstep = 0
    running = 0.0
    ntok = 0
    for ep in range(args.epochs):
        order = list(range(len(tr)))
        random.Random(42 + ep).shuffle(order)
        for i in range(0, len(order), args.micro):
            batch = [tr[j] for j in order[i:i + args.micro]]
            x, y = collate(batch)
            x, y = x.to(dev), y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False):
                logits = model(x)
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                                       y[:, 1:].reshape(-1), ignore_index=-100)
            (loss / args.accum).backward()
            running += loss.item()
            ntok += int(x.numel())
            if (i // args.micro + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                for g in opt.param_groups:
                    g["lr"] = lr_at(gstep)
                opt.step(); opt.zero_grad(set_to_none=True)
                gstep += 1
                if gstep % 10 == 0:
                    print(f"step {gstep}/{total_steps} loss={running/10:.4f} "
                          f"lr={lr_at(gstep):.2e} tok/s={ntok/(time.time()-t0):,.0f} "
                          f"elapsed={time.time()-t0:.0f}s", flush=True)
                    running = 0.0
                if gstep % 100 == 0:  # 落ちても途中モデルが残るよう（約10分毎）
                    step_dir = out / f"step-{gstep:06d}"
                    step_dir.mkdir(exist_ok=True)
                    torch.save({"model": {k: v.detach().to(torch.bfloat16)
                                          for k, v in model.state_dict().items()}},
                               step_dir / "lit_model.pth")
                    print(f"  saved intermediate {step_dir.name}", flush=True)
                if gstep >= total_steps:
                    break
        if gstep >= total_steps:
            break

    # 最終val loss（アシスタントのみ）
    model.eval()
    vl = 0.0; n = 0
    with torch.no_grad():
        for i in range(0, min(len(va), 400), args.micro):
            x, y = collate(va[i:i + args.micro]); x, y = x.to(dev), y.to(dev)
            logits = model(x)
            l = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                                y[:, 1:].reshape(-1), ignore_index=-100)
            vl += l.item(); n += 1
    print(f"FINAL val_loss={vl/max(1,n):.4f} wall={time.time()-t0:.0f}s", flush=True)

    out = P / f"out/{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}},
               out / "lit_model.pth")
    shutil.copy2(P / "out/main_3b_t2/final/model_config.yaml", out / "model_config.yaml")
    for f in ("tokenizer.model", "tokenizer_config.json"):
        shutil.copy2(P / f"tokenizer/litgpt_T2/{f}", out / f)
    print(f"SFT_DONE tag={args.tag} out={out}", flush=True)


if __name__ == "__main__":
    main()
