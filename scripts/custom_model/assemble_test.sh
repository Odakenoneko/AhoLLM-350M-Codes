#!/usr/bin/env bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set -euo pipefail
P="$ROOT"
CM="$P/scripts/custom_model"
ST="$P/out/ahollm_test"
mkdir -p "$ST"
cp -f "$CM/configuration_ahollm.py" "$CM/modeling_ahollm.py" "$ST/"
cp -f "$P/out/export_sft_v1/model.safetensors" "$ST/model.safetensors"
for f in tokenizer.model tokenizer_config.json generation_config.json; do
  cp -f "$P/out/export_sft_v1/$f" "$ST/$f"
done
"$HOME/venvs/ja350m/bin/python" - <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "$ROOT/scripts/custom_model")
from configuration_ahollm import AhoLLMConfig
st = Path("$ROOT/out/ahollm_test")
cfg = AhoLLMConfig(
    vocab_size=32768, hidden_size=960, intermediate_size=2560,
    num_hidden_layers=32, num_attention_heads=15, num_key_value_heads=5,
    head_dim=64, hidden_act='silu', max_position_embeddings=2048,
    rms_norm_eps=1e-5, rope_theta=10000.0, rope_n_elem=16,
    tie_word_embeddings=False, bos_token_id=1, eos_token_id=2, pad_token_id=0,
)
cfg.architectures = ['AhoLLMForCausalLM']
cfg.save_pretrained(st)
p = st / 'config.json'
d = json.loads(p.read_text(encoding='utf-8'))
d['auto_map'] = {
    'AutoConfig': 'configuration_ahollm.AhoLLMConfig',
    'AutoModelForCausalLM': 'modeling_ahollm.AhoLLMForCausalLM',
}
p.write_text(json.dumps(d, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print('config written:', p)
print(json.dumps({k: d.get(k) for k in ('architectures', 'model_type', 'rope_n_elem', 'auto_map')}, indent=2))
PY
echo '=== staging ==='
ls -lh "$ST"
