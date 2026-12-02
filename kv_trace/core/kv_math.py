"""KV memory math: bytes per token from the model architecture, and how many tokens / blocks a
VRAM budget holds after the weights.

    bytes/token = 2 (K and V) x layers x kv_heads x head_dim x bytes per element
    MLA models (DeepSeek-V2/V3) cache one latent per layer: layers x (kv_lora_rank + rope dim) x bytes
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "auto": 2, "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 1, "int8": 1, "int4": 0.5}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    layers: int
    kv_heads: int
    head_dim: int
    hidden: int
    heads: int
    ffn: int
    vocab: int
    tied_embeddings: bool = False
    kv_lora_rank: int = 0      # MLA
    rope_head_dim: int = 0     # MLA
    params_override: float = 0.0

    def kv_bytes_per_token(self, kv_dtype: str = "bf16") -> float:
        b = DTYPE_BYTES[kv_dtype]
        if self.kv_lora_rank:
            return self.layers * (self.kv_lora_rank + self.rope_head_dim) * b
        return 2 * self.layers * self.kv_heads * self.head_dim * b

    @property
    def params(self) -> float:
        if self.params_override:
            return self.params_override
        attn = self.hidden * self.heads * self.head_dim * 2 + self.hidden * self.kv_heads * self.head_dim * 2
        mlp = 3 * self.hidden * self.ffn
        emb = self.vocab * self.hidden * (1 if self.tied_embeddings else 2)
        return self.layers * (attn + mlp) + emb

    def prefill_flops(self, tokens: int) -> float:
        """~2 x params FLOPs per token (attention over the context ignored)."""
        return 2 * self.params * tokens


PRESETS = {
    "llama-3.1-8b": ModelSpec("Llama-3.1-8B", 32, 8, 128, 4096, 32, 14336, 128256),
    "llama-3.1-70b": ModelSpec("Llama-3.1-70B", 80, 8, 128, 8192, 64, 28672, 128256),
    "qwen2.5-7b": ModelSpec("Qwen2.5-7B", 28, 4, 128, 3584, 28, 18944, 152064),
    "qwen2.5-32b": ModelSpec("Qwen2.5-32B", 64, 8, 128, 5120, 40, 27648, 152064),
    "qwen3-8b": ModelSpec("Qwen3-8B", 36, 8, 128, 4096, 32, 12288, 151936),
    "mistral-7b": ModelSpec("Mistral-7B", 32, 8, 128, 4096, 32, 14336, 32768),
    "gemma-2-9b": ModelSpec("Gemma-2-9B", 42, 8, 256, 3584, 16, 14336, 256000, tied_embeddings=True),
}
ALIASES = {"meta-llama/llama-3.1-8b-instruct": "llama-3.1-8b", "meta-llama/llama-3.1-70b-instruct": "llama-3.1-70b",
           "qwen/qwen2.5-7b-instruct": "qwen2.5-7b", "qwen/qwen2.5-32b-instruct": "qwen2.5-32b",
           "qwen/qwen3-8b": "qwen3-8b", "mistralai/mistral-7b-instruct-v0.3": "mistral-7b"}


def from_config(cfg: dict, name: str = "model") -> ModelSpec:
    cfg = cfg.get("text_config", cfg)
    heads = cfg["num_attention_heads"]
    hidden = cfg["hidden_size"]
    return ModelSpec(
        name=name, layers=cfg["num_hidden_layers"], kv_heads=cfg.get("num_key_value_heads", heads),
        head_dim=cfg.get("head_dim") or hidden // heads, hidden=hidden, heads=heads,
        ffn=cfg.get("intermediate_size", 4 * hidden), vocab=cfg.get("vocab_size", 32000),
        tied_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        kv_lora_rank=cfg.get("kv_lora_rank") or 0, rope_head_dim=cfg.get("qk_rope_head_dim") or 0)


def load_spec(name: str) -> ModelSpec:
    """A preset name, a path to config.json (or its directory), or a Hugging Face model id."""
    key = ALIASES.get(name.lower(), name.lower())
    if key in PRESETS:
        return PRESETS[key]
    p = Path(name)
    if p.is_dir():
        p = p / "config.json"
    if p.is_file():
        return from_config(json.loads(p.read_text()), p.parent.name or name)
    try:
        from transformers import AutoConfig
    except ImportError:
        raise SystemExit(f"unknown model {name!r}: use a preset ({', '.join(PRESETS)}), a config.json, or install the hf extra")
    return from_config(AutoConfig.from_pretrained(name).to_dict(), name)


@dataclass
class Capacity:
    spec: ModelSpec
    kv_dtype: str
    bytes_per_token: float
    weights_gb: float
    kv_gb: float
    tokens: int
    block_size: int

    @property
    def blocks(self) -> int:
        return self.tokens // self.block_size

    def describe(self, vram_gb: float, util: float, tp: int, reserve_gb: float) -> str:
        return (f"{self.spec.name}, {self.kv_dtype} KV: {self.bytes_per_token / 1024:,.0f} KiB/token · "
                f"{tp}×{vram_gb:g} GB × {util:g} − {self.weights_gb:.1f} GB weights − {reserve_gb * tp:g} GB reserve "
                f"→ {self.kv_gb:.1f} GB KV = {self.tokens:,} tokens ({self.blocks:,} blocks of {self.block_size})")


GIB = 1024 ** 3


def capacity(spec: ModelSpec, vram_gb: float = 80, util: float = 0.9, kv_dtype: str = "bf16",
             weight_dtype: str = "bf16", tp: int = 1, reserve_gb: float = 1.5, block_size: int = 16,
             kv_tokens: int | None = None) -> Capacity:
    """KV space = tp x (vram x util - reserve) - weights. `kv_tokens` overrides (e.g. the number a
    real vLLM server printed as 'GPU KV cache size')."""
    bpt = spec.kv_bytes_per_token(kv_dtype)
    weights = spec.params * DTYPE_BYTES[weight_dtype] / GIB
    kv_gb = max(0.0, tp * (vram_gb * util - reserve_gb) - weights)
    tokens = kv_tokens if kv_tokens is not None else int(kv_gb * GIB / bpt)
    if kv_tokens is not None:
        kv_gb = kv_tokens * bpt / GIB
    return Capacity(spec, kv_dtype, bpt, weights, kv_gb, tokens - tokens % block_size, block_size)
