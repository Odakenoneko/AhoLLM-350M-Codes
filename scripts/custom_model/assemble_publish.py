#!/usr/bin/env python3
"""AhoLLM-350M v1.0 配布フォルダを組み立てる。

- 重み: out/export_sft_v1/model.safetensors（Qwen3形式キーだが、カスタム実装のキーと一致するよう設計）
- config: AhoLLMConfig（model_type=ahollm, rope_n_elem=16, auto_map付き）
- 同梱: configuration_ahollm.py / modeling_ahollm.py / chat_template.jinja / publish_README.md→README.md / tokenizer一式

使い方: python scripts/custom_model/assemble_publish.py [out_dir]
"""
import json, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2].parent / "AhoLLM-350M-v1.0"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE))
from configuration_ahollm import AhoLLMConfig  # noqa: E402

cfg = AhoLLMConfig(
    vocab_size=32768, hidden_size=960, intermediate_size=2560,
    num_hidden_layers=32, num_attention_heads=15, num_key_value_heads=5,
    head_dim=64, hidden_act="silu", max_position_embeddings=2048,
    rms_norm_eps=1e-5, rope_theta=10000.0, rope_n_elem=16,
    tie_word_embeddings=False, bos_token_id=1, eos_token_id=2, pad_token_id=2,
)
cfg.architectures = ["AhoLLMForCausalLM"]
cfg.save_pretrained(OUT)
p = OUT / "config.json"
d = json.loads(p.read_text(encoding="utf-8"))
d["auto_map"] = {
    "AutoConfig": "configuration_ahollm.AhoLLMConfig",
    "AutoModelForCausalLM": "modeling_ahollm.AhoLLMForCausalLM",
}
p.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

for name in ("configuration_ahollm.py", "modeling_ahollm.py", "chat_template.jinja"):
    shutil.copy2(HERE / name, OUT / name)
if (HERE / "NOTICE.md").exists():
    shutil.copy2(HERE / "NOTICE.md", OUT / "NOTICE.md")
if (HERE / "LICENSE.txt").exists():
    shutil.copy2(HERE / "LICENSE.txt", OUT / "LICENSE")
shutil.copy2(P / "out/export_sft_v1/model.safetensors", OUT / "model.safetensors")
for name in ("tokenizer.model", "tokenizer_config.json"):
    shutil.copy2(P / "out/export_sft_v1" / name, OUT / name)
(OUT / "generation_config.json").write_text(
    json.dumps({"bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 2}, indent=2) + "\n",
    encoding="utf-8",
)
shutil.copy2(HERE / "publish_README.md", OUT / "README.md")
print(f"PUBLISH_ASSEMBLED -> {OUT}")
for f in sorted(OUT.iterdir()):
    print(f"  {f.name}: {f.stat().st_size/1e6:.3f}MB" if f.is_file() else f"  {f.name}/")
