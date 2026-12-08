"""AhoLLM-350M カスタムモデル実装（Hugging Face transformers 用）。

設計（LitGPT での学習時と同一）:
- RMSNorm（float32 で計算し入力dtypeへ戻す）
- GQA: 15 Q heads / 5 KV heads, head_dim=64
- QK-norm: 各ヘッド内の RMSNorm（RoPE の前）
- **Partial RoPE**: 先頭 `rope_n_elem`(=16) 次元だけに回転を適用し、残り48次元はそのまま。
  周波数は `1 / theta^(i/rope_n_elem)`（分母は head_dim ではなく rope_n_elem）
- Parallel residual: attn と MLP の入力はどちらもブロック入力（それぞれ norm_1 / norm_2）
- SwiGLU MLP、最終 norm、**untied** lm_head
"""
import torch
import torch.nn.functional as F
from torch import nn

try:
    from .configuration_ahollm import AhoLLMConfig
except ImportError:
    from configuration_ahollm import AhoLLMConfig

from transformers import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

try:
    from transformers import GenerationMixin
except Exception:  # pragma: no cover
    class GenerationMixin:  # noqa
        pass


class AhoLLMRMSNorm(nn.Module):
    def __init__(self, size, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        norm_x = torch.mean(x * x, dim=-1, keepdim=True)
        x_normed = x * torch.rsqrt(norm_x + self.eps)
        return (x_normed * self.weight.float()).to(dtype=dtype)


class AhoLLMRotaryEmbedding(nn.Module):
    # NOTE: inv_freq をバッファに持つと meta 初期化経由のロードで未初期化値が残るため、
    # forward 時に都度計算する（8要素のみでコストは無視できる）。
    def __init__(self, config):
        super().__init__()
        self.rope_n_elem = int(config.rope_n_elem)
        self.rope_theta = float(config.rope_theta)

    def forward(self, x, position_ids):
        device = x.device
        exponents = (
            torch.arange(0, self.rope_n_elem, 2, device=device, dtype=torch.float32)
            / self.rope_n_elem
        )
        inv_freq = 1.0 / (self.rope_theta**exponents)
        freqs = position_ids[..., None].float() * inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_partial_rope(q, k, cos, sin, rope_n_elem):
    # q, k: (B, H, T, D) / cos, sin: (B, T, rope_n_elem)
    cos_b = cos.unsqueeze(1).to(dtype=q.dtype)
    sin_b = sin.unsqueeze(1).to(dtype=k.dtype)
    q_rot = q[..., :rope_n_elem]
    k_rot = k[..., :rope_n_elem]
    q_roped = q_rot * cos_b + _rotate_half(q_rot) * sin_b
    k_roped = k_rot * cos_b + _rotate_half(k_rot) * sin_b
    if q.shape[-1] > rope_n_elem:
        q = torch.cat((q_roped, q[..., rope_n_elem:]), dim=-1)
        k = torch.cat((k_roped, k[..., rope_n_elem:]), dim=-1)
    else:
        q, k = q_roped, k_roped
    return q, k


class AhoLLMAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rope_n_elem = config.rope_n_elem
        hidden = config.hidden_size
        self.q_proj = nn.Linear(hidden, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden, bias=False)
        self.q_norm = AhoLLMRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = AhoLLMRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.scaling = self.head_dim**-0.5

    def forward(self, hidden, cos, sin, attention_mask=None):
        bsz, seq, _ = hidden.shape
        q = self.q_proj(hidden).view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = _apply_partial_rope(q, k, cos, sin, self.rope_n_elem)
        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if attention_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask, is_causal=False, scale=self.scaling
            )
        out = out.transpose(1, 2).reshape(bsz, seq, self.num_heads * self.head_dim)
        return self.o_proj(out)


class AhoLLMMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class AhoLLMDecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = AhoLLMRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = AhoLLMRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = AhoLLMAttention(config)
        self.mlp = AhoLLMMLP(config)

    def forward(self, hidden, cos, sin, attention_mask=None):
        # Parallel residual（学習時と同一）: 両normともブロック入力から取る
        attn_out = self.self_attn(self.input_layernorm(hidden), cos, sin, attention_mask)
        mlp_in = self.post_attention_layernorm(hidden)
        hidden = hidden + attn_out
        hidden = hidden + self.mlp(mlp_in)
        return hidden


class AhoLLMModel(PreTrainedModel):
    config_class = AhoLLMConfig

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([AhoLLMDecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = AhoLLMRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = AhoLLMRotaryEmbedding(config)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, **kwargs):
        if input_ids is None:
            raise ValueError("input_ids is required")
        bsz, seq = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(seq, device=input_ids.device).unsqueeze(0).expand(bsz, seq)
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(hidden, position_ids)
        attn_mask = None
        if attention_mask is not None and attention_mask.shape[1] == seq:
            causal = torch.ones(seq, seq, dtype=torch.bool, device=input_ids.device).tril()
            pad = attention_mask[:, None, None, :].bool()
            attn_mask = causal.unsqueeze(0).unsqueeze(0) & pad
            if not attn_mask.all():
                pass
            else:
                attn_mask = None
        for layer in self.layers:
            hidden = layer(hidden, cos, sin, attn_mask)
        hidden = self.norm(hidden)
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=None)


class AhoLLMForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = AhoLLMConfig
    _supports_cache_class = False

    def __init__(self, config):
        super().__init__(config)
        self.model = AhoLLMModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, **kwargs):
        # キャッシュなしで毎ステップ全入力を再計算する（正確な互換性のため）
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, labels=None, **kwargs):
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids
        )
        logits = self.lm_head(outputs.last_hidden_state)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)).float(), labels[:, 1:].reshape(-1)
            )
        return CausalLMOutputWithPast(logits=logits, loss=loss, past_key_values=None)


# 別名（名前の揺れ対策）
Ja350MConfig = AhoLLMConfig
Ja350MForCausalLM = AhoLLMForCausalLM
