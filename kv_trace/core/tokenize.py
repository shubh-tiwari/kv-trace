"""Tokenization. With `--tokenizer <hf name>` the real tokenizer is used (needs the `hf` extra);
otherwise a deterministic approximation: words and punctuation, long words split into 4-char
pieces (~1.3 tokens per English word). Exact ids don't matter for cache simulation, only that the
same text gives the same ids and different text gives different ids."""

from __future__ import annotations

import hashlib
import re
from typing import Callable

from .schema import Request

Tokenizer = Callable[[str], list[int]]
_PIECE = re.compile(r" ?[A-Za-z]+| ?\d{1,3}| ?[^\sA-Za-z\d]|\s+")


def _id(piece: str) -> int:
    return int.from_bytes(hashlib.blake2b(piece.encode(), digest_size=4).digest(), "little")


def approx_tokenizer(text: str) -> list[int]:
    out = []
    for m in _PIECE.finditer(text):
        p = m.group(0)
        if len(p) > 6 and p.strip().isalpha():
            out += [_id(p[i:i + 4]) for i in range(0, len(p), 4)]
        else:
            out.append(_id(p))
    return out


def hf_tokenizer(name: str) -> Tokenizer:
    try:
        from transformers import AutoTokenizer
    except ImportError as e:  # pragma: no cover
        raise SystemExit(f"--tokenizer needs the hf extra: uv add 'kv-trace[hf]' ({e})")
    tok = AutoTokenizer.from_pretrained(name)
    return lambda text: tok.encode(text, add_special_tokens=False)


def get_tokenizer(name: str | None) -> Tokenizer:
    return hf_tokenizer(name) if name and name != "approx" else approx_tokenizer


def tokenize_trace(reqs: list[Request], tok: Tokenizer) -> None:
    """Fill `tokens` and per-segment `bounds`. Segments are tokenized separately and concatenated,
    as chat templates put delimiters between them anyway."""
    cache: dict[str, list[int]] = {}
    for r in reqs:
        r.tokens, r.bounds = [], []
        for s in r.segments:
            if s.image is not None:
                ids = [_id(f"img:{s.image}:{i}") for i in range(s.image_tokens)]
            else:
                ids = cache.get(s.text)
                if ids is None:
                    ids = cache[s.text] = tok(s.text)
            r.bounds.append((len(r.tokens), len(r.tokens) + len(ids)))
            r.tokens.extend(ids)
