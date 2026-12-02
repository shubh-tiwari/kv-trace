# kv-trace

**Replay request traces through simulated KV caches, and see exactly where prefix-cache hits are lost.**

Prefix caching reuses KV states across shared prompt prefixes. It cuts prefill compute and time to first token (TTFT). Agent and multi-turn workloads lose those hits in four ways:

- **Prefix busters.** One changed token (a timestamp, reordered tools, an injected memory block) invalidates every block after it.
- **VRAM pressure.** LRU eviction drops hot prefixes before the next turn arrives.
- **Routing scatter.** Round-robin sends a session's next turn to a replica that doesn't hold its prefix.
- **Layout.** Volatile content placed ahead of reusable content.

kv-trace finds all four from a `.jsonl` trace, without needing a GPU.

```mermaid
flowchart LR
    T([trace.jsonl]) --> K[tokenize<br/>+ KV bytes/token from config.json]
    K --> E{replay through<br/>block cache · radix cache}
    E --> S[simulate<br/>hit rate, recompute, eviction, TTFT]
    E --> R[route-sim<br/>N replicas × policy]
    K --> D[buster-diff<br/>where and why prefixes diverge]
    K --> L[layout-check<br/>reorder, then replay again]
    classDef input fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef core fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef out fill:#dcfce7,stroke:#16a34a,color:#14532d
    class T input
    class K,E core
    class S,R,D,L out
    linkStyle default stroke:#94a3b8,stroke-width:1.5px
```

On the bundled agent workload (30 sessions, Llama-3.1-8B on a 24 GB GPU):

| | As traced | After `layout-check` fixes |
|---|---|---|
| Prefix-cache hit rate | 27% | **85%** |
| Prefill tokens recomputed | 405k | **84k** |
| TTFT p50 / p95 | 231 / 454 ms | **56 / 80 ms** |

Across 4 replicas, round-robin routing drops the hit rate from 49% to 35%. Prefix-aware routing keeps 47%, and session affinity keeps 48%.

## Commands

```bash
kv-trace demo trace.jsonl                                  # synthetic agent trace with typical busters
kv-trace kv-math   --model llama-3.1-8b --vram-gb 24 --kv-dtype bf16,fp8
kv-trace simulate  trace.jsonl --model llama-3.1-8b --vram-gb 24 --kv-dtype bf16,fp8 --cpu-gb 64
kv-trace buster-diff  trace.jsonl
kv-trace layout-check trace.jsonl --write fixed.jsonl
kv-trace route-sim    trace.jsonl --replicas 4
kv-trace calibrate    trace.jsonl --endpoint http://localhost:8000 --served-model <name> \
                      --tokenizer <hf tokenizer> --kv-tokens <from vLLM startup log>
```

- **`kv-math`** works out KV bytes per token from the model architecture (GQA, and MLA for DeepSeek-style models), then how many tokens and blocks fit after the weights. Use a preset, a `config.json` path, or a Hugging Face id.
- **`simulate`** replays the trace through both engines over time:
  - **block** (vLLM-style): full blocks only, chained hashes keyed by LoRA and cache salt, the last token always recomputed, LRU eviction tail-first, and an optional CPU offload tier.
  - **radix** (SGLang-style): token-level matching, node splits, and LRU eviction of unlocked leaves.

  Running requests pin their memory, so memory pressure shows up as queueing and TTFT. `--min-hit-rate` exits 1 for CI.
- **`buster-diff`** finds the token where each follow-up request stops sharing its session prefix. It names the cause: timestamp, tool order, unsorted JSON keys, inserted segment, dynamic id, LoRA or salt change, or whitespace.
- **`layout-check`** classifies segments as static, per-session, history or volatile, and flags volatile content ahead of reusable content. It sorts tool JSON consistently, reorders the trace, and replays it to measure the gain.
- **`route-sim`** compares round-robin, least-loaded, prefix-aware (with a load cap) and session-affinity routing across N replicas.
- **`calibrate`** replays the trace against a real vLLM server as token ids. It then compares the server's `prefix_cache_hits` counter with the simulated hit rate at the same KV capacity.

## Trace format

```json
{"request_id": "r1", "session_id": "s1", "t": 12.5, "output_tokens": 180, "lora": null,
 "segments": [{"role": "system", "kind": "static_prompt", "text": "You are ..."},
              {"role": "tools",  "kind": "tool_defs",     "text": "[{\"name\": \"search_flights\", ...}]"},
              {"role": "user",   "kind": "image", "image": "sha256:ab12...", "tokens": 576},
              {"role": "user",   "kind": "turn_input",    "text": "Find flights DEL to NRT"}]}
```

`t` (arrival in seconds) and `output_tokens` drive the timing. Without `--tokenizer`, a built-in approximation is used, which is enough for finding where prompts diverge. Use the real tokenizer for exact counts (`uv add "kv-trace[hf]"`). [`examples/sample_agent_trace.jsonl`](examples/sample_agent_trace.jsonl) is a small sample.

## Layout

```
kv_trace/
  core/       trace schema, tokenizer, KV memory math
  engines/    block_cache (vLLM-style), radix_cache (SGLang-style)
  analysis/   replay, buster_diff, layout, calibrate
  synthetic/  demo trace generator
```

## Dev

```bash
uv sync --all-extras && uv run pytest -q
```
