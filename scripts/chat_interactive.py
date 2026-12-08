#!/usr/bin/env python3
"""SFTモデルとの対話CLI（LitGPT 重みを直接ロード＝数値的に正確）。

使い方: python scripts/chat_interactive.py [tag] [--temp 0.7]
  tag 例: sft_main / sft_pilot
  「quit」または「exit」で終了。
"""
import sys, torch
from pathlib import Path
import sentencepiece as spm
from litgpt.config import Config
from litgpt.model import GPT

P = Path(__file__).resolve().parents[1]
tag = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "sft_main"
temp = 0.7
if "--temp" in sys.argv:
    temp = float(sys.argv[sys.argv.index("--temp") + 1])

cfg = Config(name="ja350m-mobilellm", block_size=2048, vocab_size=32768, padded_vocab_size=32768,
             n_layer=32, n_embd=960, n_head=15, n_query_groups=5, head_size=64,
             intermediate_size=2560, mlp_class_name="LLaMAMLP", norm_class_name="RMSNorm",
             norm_eps=1e-5, norm_qk=True, norm_qk_type="default", rope_base=10000,
             bias=False, attn_bias=False)
ckpt = P / f"out/{tag}/lit_model.pth"
raw = torch.load(ckpt, map_location="cpu", weights_only=True)
model = GPT(cfg); model.load_state_dict(raw["model"] if "model" in raw else raw)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model.to(dev).eval()
sp = spm.SentencePieceProcessor(model_file=str(P / "tokenizer/litgpt_T2/tokenizer.model"))
print(f"モデル: {tag} / device={dev} / 'quit'で終了", flush=True)

history = ""  # これまでのやり取り（テキスト）


def build(user):
    global history
    core = history + f"### ユーザー:\n{user}\n### アシスタント:\n"
    ids = [sp.bos_id()] + sp.encode(core, out_type=int)
    if len(ids) > 1900:  # 古い履歴を少し捨てる
        ids = ids[-1900:]
        core = sp.decode(ids)
    return ids, core


def generate(ids, n=120):
    x = torch.tensor(ids, device=dev).unsqueeze(0)
    out = []
    with torch.no_grad():
        for _ in range(n):
            lg = model(x)[0, -1].float() / temp
            v, ix = lg.topk(40)
            nxt = int(ix[torch.multinomial(torch.softmax(v, -1), 1).item()])
            if nxt == sp.eos_id():
                break
            out.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device=dev)], 1)
    return sp.decode(out)


while True:
    try:
        user = input("ユーザー> ").strip()
    except (EOFError, KeyboardInterrupt):
        print(); break
    if not user or user.lower() in ("quit", "exit"):
        print("終了します"); break
    ids, core = build(user)
    ans = generate(ids).strip()
    print(f"アシスタント> {ans}\n", flush=True)
    history = core + ans + "\n"
