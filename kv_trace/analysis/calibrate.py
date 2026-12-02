"""Check the simulator against a real vLLM server: replay the trace as token ids (so tokenization
matches exactly), then read the server's prefix-cache counters from /metrics and compare its hit
rate with the simulated one for the same KV capacity.

Use the same tokenizer as the served model (--tokenizer), and pass the server's KV size
(--kv-tokens, printed by vLLM at startup as 'GPU KV cache size') so capacities match."""

from __future__ import annotations

import asyncio
import re

import httpx

from ..core.schema import Request

COUNTERS = {"queries": re.compile(r"^vllm:prefix_cache_queries(_total)?(\{[^}]*\})?\s+([0-9.eE+-]+)$"),
            "hits": re.compile(r"^vllm:prefix_cache_hits(_total)?(\{[^}]*\})?\s+([0-9.eE+-]+)$")}


def parse_metrics(text: str) -> dict[str, float]:
    out = {k: 0.0 for k in COUNTERS}
    for line in text.splitlines():
        for k, rx in COUNTERS.items():
            m = rx.match(line.strip())
            if m:
                out[k] += float(m.group(3))
    return out


async def measure(reqs: list[Request], base_url: str, model: str, concurrency: int = 1, max_output: int = 256,
                  transport: httpx.AsyncBaseTransport | None = None, api_key: str | None = None) -> dict:
    root = base_url.rstrip("/").removesuffix("/v1")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(timeout=300, transport=transport, headers=headers) as c:
        before = parse_metrics((await c.get(f"{root}/metrics")).text)
        sem = asyncio.Semaphore(concurrency)

        async def one(r: Request) -> None:
            async with sem:
                body = {"model": model, "prompt": r.tokens, "max_tokens": max(1, min(r.output_tokens, max_output)),
                        "temperature": 0, "ignore_eos": True}
                if r.lora:
                    body["model"] = r.lora
                if r.cache_salt:
                    body["cache_salt"] = r.cache_salt
                resp = await c.post(f"{root}/v1/completions", json=body)
                resp.raise_for_status()

        ordered = sorted(reqs, key=lambda r: (r.t or 0.0))
        if concurrency == 1:
            for r in ordered:
                await one(r)
        else:
            await asyncio.gather(*(one(r) for r in ordered))
        after = parse_metrics((await c.get(f"{root}/metrics")).text)
    q, h = after["queries"] - before["queries"], after["hits"] - before["hits"]
    return {"queried_tokens": q, "hit_tokens": h, "hit_rate": h / q if q else 0.0}
