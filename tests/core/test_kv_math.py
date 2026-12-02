import pytest

from kv_trace.core.kv_math import PRESETS, capacity, from_config, load_spec


def test_bytes_per_token():
    s = PRESETS["llama-3.1-8b"]
    assert s.kv_bytes_per_token("bf16") == 2 * 32 * 8 * 128 * 2 == 131072
    assert s.kv_bytes_per_token("fp8") == 65536
    assert s.params == pytest.approx(8.03e9, rel=0.02)
    assert PRESETS["llama-3.1-70b"].params == pytest.approx(70.6e9, rel=0.02)


def test_capacity():
    s = PRESETS["llama-3.1-8b"]
    bf, f8 = capacity(s, 24, kv_dtype="bf16"), capacity(s, 24, kv_dtype="fp8")
    assert f8.tokens == pytest.approx(2 * bf.tokens, abs=16) and bf.tokens % 16 == 0
    assert capacity(s, 80, tp=2).kv_gb > 2 * capacity(s, 80).kv_gb  # weights split across GPUs
    assert capacity(s, 8).tokens == 0                                # doesn't fit
    assert capacity(s, 24, kv_tokens=10000).tokens == 10000 - 10000 % 16


def test_from_config_gqa_and_mla(tmp_path):
    gqa = from_config({"num_hidden_layers": 2, "num_attention_heads": 8, "num_key_value_heads": 2, "hidden_size": 512})
    assert gqa.head_dim == 64 and gqa.kv_bytes_per_token("bf16") == 2 * 2 * 2 * 64 * 2
    mla = from_config({"num_hidden_layers": 61, "num_attention_heads": 128, "hidden_size": 7168,
                       "kv_lora_rank": 512, "qk_rope_head_dim": 64})
    assert mla.kv_bytes_per_token("bf16") == 61 * (512 + 64) * 2
    (tmp_path / "config.json").write_text('{"num_hidden_layers": 4, "num_attention_heads": 4, "hidden_size": 256}')
    assert load_spec(str(tmp_path)).layers == 4
    assert load_spec("meta-llama/Llama-3.1-8B-Instruct").name == "Llama-3.1-8B"
