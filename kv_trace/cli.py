from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .core.kv_math import PRESETS, capacity, load_spec
from .core.schema import assign_times, dump_trace, load_trace
from .core.tokenize import get_tokenizer, tokenize_trace


def _table(rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = []
    for n, r in enumerate(rows):
        lines.append("  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))))
        if n == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def _write(path: str | None, obj) -> None:
    if path:
        Path(path).write_text(json.dumps(obj, indent=2) + "\n")
        print(f"\nwrote {path}")


def _trace(a):
    reqs = load_trace(a.trace)
    tokenize_trace(reqs, get_tokenizer(a.tokenizer))
    assign_times(reqs, a.rate)
    return reqs


def _caps(a, kv_dtype: str | None = None):
    spec = load_spec(a.model)
    return spec, capacity(spec, a.vram_gb, a.gpu_util, kv_dtype or a.kv_dtype.split(",")[0], a.weight_dtype, a.tp,
                          a.reserve_gb, a.block_size, a.kv_tokens)


def _cost(a):
    from .analysis.replay import CostModel
    return CostModel(a.base_ms, a.prefill_tps, a.decode_tps)


def _factory(engine: str, cap, a):
    from .engines import BlockCache, RadixCache
    if engine == "block":
        cpu_blocks = int(a.cpu_gb * 1024 ** 3 / (cap.bytes_per_token * a.block_size)) if a.cpu_gb else 0
        return lambda: BlockCache(cap.blocks, a.block_size, cpu_blocks)
    if engine == "radix":
        return lambda: RadixCache(cap.tokens)
    raise SystemExit(f"engine must be block or radix, got {engine!r}")


def _row(label: str, r, spec) -> list[str]:
    return [label, f"{r.hit_rate:.1%}", f"{r.computed_tokens:,}", f"{r.reused_tokens:,}", f"{r.evicted_tokens:,}",
            f"{r.ttft(0.5):,.0f} ms", f"{r.ttft(0.95):,.0f} ms", f"{r.queue_p95:,.0f} ms",
            f"{r.prefill_tflops_saved(spec):,.0f}", str(r.rejected)]


HEAD = ["run", "hit rate", "prefill computed", "reused", "evicted", "TTFT p50", "TTFT p95", "queue p95", "TFLOPs saved", "rejected"]


# --------------------------------------------------------------------------- commands


def cmd_demo(a) -> int:
    from .synthetic.generate import generate
    reqs = generate(a.sessions, a.seed)
    dump_trace(reqs, a.out)
    print(f"wrote {len(reqs)} requests in {a.sessions} sessions to {a.out}")
    print(f"try:  kv-trace simulate {a.out} --model llama-3.1-8b --vram-gb 24")
    print(f"      kv-trace buster-diff {a.out}")
    return 0


def cmd_kv_math(a) -> int:
    spec = load_spec(a.model)
    print(f"{spec.name}: {spec.layers} layers, {spec.kv_heads} KV heads × {spec.head_dim} dim, ~{spec.params / 1e9:.1f}B params\n")
    rows = [["KV dtype", "bytes/token", "KV GB", "tokens", "blocks", "32k-token contexts"]]
    for dt in a.kv_dtype.split(","):
        c = capacity(spec, a.vram_gb, a.gpu_util, dt, a.weight_dtype, a.tp, a.reserve_gb, a.block_size)
        rows.append([dt, f"{c.bytes_per_token / 1024:,.0f} KiB", f"{c.kv_gb:.1f}", f"{c.tokens:,}", f"{c.blocks:,}",
                     f"{c.tokens / 32768:.1f}"])
    print(_table(rows))
    c = capacity(spec, a.vram_gb, a.gpu_util, a.kv_dtype.split(",")[0], a.weight_dtype, a.tp, a.reserve_gb, a.block_size)
    print("\n" + c.describe(a.vram_gb, a.gpu_util, a.tp, a.reserve_gb))
    return 0


def cmd_simulate(a) -> int:
    from .analysis.replay import replay
    reqs = _trace(a)
    rows, out, worst = [HEAD], [], 1.0
    spec = None
    for dt in a.kv_dtype.split(","):
        spec, cap = _caps(a, dt)
        print(cap.describe(a.vram_gb, a.gpu_util, a.tp, a.reserve_gb))
        for engine in a.engine.split(","):
            r = replay(reqs, _factory(engine, cap, a), cost=_cost(a))
            label = f"{engine} · {dt}" + (f" + {a.cpu_gb:g} GB CPU" if engine == "block" and a.cpu_gb else "")
            rows.append(_row(label, r, spec))
            out.append({"kv_dtype": dt, **r.summary(spec)})
            worst = min(worst, r.hit_rate)
    sessions = len({r.session for r in reqs})
    print(f"\n{len(reqs)} requests, {sessions} sessions, {sum(r.prompt_len for r in reqs):,} prompt tokens\n")
    print(_table(rows))
    _write(a.json, out)
    if a.min_hit_rate is not None and worst < a.min_hit_rate:
        print(f"\n✖ hit rate {worst:.1%} is below --min-hit-rate {a.min_hit_rate:.1%}")
        return 1
    return 0


def cmd_buster_diff(a) -> int:
    from .analysis.buster_diff import session_divergences, summarize
    reqs = _trace(a)
    divs = session_divergences(reqs)
    pairs = sum(max(0, n - 1) for n in _session_sizes(reqs))
    bad = [d for d in divs if not d.expected]
    lost = sum(d.lost_tokens for d in bad)
    total = sum(r.prompt_len for r in reqs)
    tail = len(divs) - len(bad)
    print(f"{len(bad)} of {pairs} follow-up requests broke their session prefix; "
          f"{lost:,} tokens recomputed that could have been reused ({lost / total:.0%} of all prompt tokens)"
          + (f"\n{tail} more diverge only in a volatile tail after the history (expected)" if tail else "") + "\n")
    rows = [["cause", "segment", "requests", "lost tokens"]]
    s = summarize(divs)
    for x in s:
        rows.append([x["cause"], x["kind"], str(x["requests"]), f"{x['lost_tokens']:,}"])
    if len(rows) > 1:
        print(_table(rows))
        print("\nexamples:")
        for x in s[: a.top]:
            print(f"  {x['cause']:<18} {x['example']}")
    _write(a.json, {"divergences": [d.__dict__ | {"lost_tokens": d.lost_tokens} for d in divs], "summary": s})
    return 0


def _session_sizes(reqs):
    from collections import Counter
    return Counter(r.session for r in reqs).values()


def cmd_layout_check(a) -> int:
    from .analysis.layout import classify_slots, lint, reorder
    from .analysis.replay import replay
    reqs = _trace(a)
    classes = classify_slots(reqs)
    findings = lint(reqs, classes)
    rows = [["segment", "role", "class"]]
    for k, c in sorted(classes.items(), key=lambda kv: ({"static": 0, "session": 1, "history": 2, "volatile": 3}[kv[1]], kv[0])):
        if c != "history" or k[2] == 0:
            rows.append([k[1] + (f"[{k[2]}]" if k[2] else ""), k[0], c])
    print(_table(rows))
    print()
    from .analysis.layout import unstable_serialization
    unstable = unstable_serialization(reqs)
    for k, n in unstable.items():
        print(f"  ✖ {k[1]!r} ({k[0]}) is re-serialized in a different order within {n} session(s): sort it (by name, sorted keys)")
    for f in findings:
        print(f"  ✖ {f}")
    if not findings and not unstable:
        print("  ✔ segments are already ordered static → session → history → volatile")
        return 0
    fixed = reorder(reqs, classes)
    tokenize_trace(fixed, get_tokenizer(a.tokenizer))
    spec, cap = _caps(a)
    before = replay(reqs, _factory(a.engine, cap, a), cost=_cost(a))
    after = replay(fixed, _factory(a.engine, cap, a), cost=_cost(a))
    print(f"\nreordered: static → session → history → volatile ({a.engine} engine, {cap.tokens:,} KV tokens)\n")
    print(_table([HEAD, _row("as traced", before, spec), _row("reordered", after, spec)]))
    if a.write:
        dump_trace(fixed, a.write)
        print(f"\nwrote the reordered trace to {a.write}")
    _write(a.json, {"findings": [str(f) for f in findings], "before": before.summary(spec), "after": after.summary(spec)})
    return 1 if a.strict else 0


def cmd_route_sim(a) -> int:
    from .analysis.replay import POLICIES, replay
    reqs = _trace(a)
    spec, cap = _caps(a)
    policies = POLICIES if a.policy == "all" else a.policy.split(",")
    rows = [HEAD]
    one = replay(reqs, _factory(a.engine, cap, a), cost=_cost(a))
    rows.append(_row("1 replica", one, spec))
    out = [one.summary(spec)]
    for p in policies:
        r = replay(reqs, _factory(a.engine, cap, a), workers=a.replicas, policy=p, cost=_cost(a))
        rows.append(_row(f"{a.replicas}× {p}", r, spec))
        out.append(r.summary(spec))
    print(f"{a.engine} engine, {cap.tokens:,} KV tokens per replica\n")
    print(_table(rows))
    _write(a.json, out)
    return 0


def cmd_calibrate(a) -> int:
    from .analysis.calibrate import measure
    from .analysis.replay import replay
    if not a.tokenizer or a.tokenizer == "approx":
        raise SystemExit("calibrate needs --tokenizer set to the served model's tokenizer")
    reqs = _trace(a)
    m = asyncio.run(measure(reqs, a.endpoint, a.served_model, a.concurrency, a.max_output))
    spec, cap = _caps(a)
    sim = replay(reqs, _factory("block", cap, a), cost=_cost(a))
    print(_table([["source", "queried tokens", "hit tokens", "hit rate"],
                  ["vLLM /metrics", f"{m['queried_tokens']:,.0f}", f"{m['hit_tokens']:,.0f}", f"{m['hit_rate']:.1%}"],
                  ["kv-trace block", f"{sim.prompt_tokens:,}", f"{sim.reused_tokens:,}", f"{sim.hit_rate:.1%}"]]))
    gap = sim.hit_rate - m["hit_rate"]
    print(f"\nsimulated − measured: {gap:+.1%}" + ("  (sequential replay; arrival timing not reproduced)" if a.concurrency == 1 else ""))
    _write(a.json, {"measured": m, "simulated": sim.summary(spec)})
    return 0


# --------------------------------------------------------------------------- argparse


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser("kv-trace", description="Replay request traces through simulated KV caches")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def trace_args(p):
        p.add_argument("trace", help="requests .jsonl")
        p.add_argument("--tokenizer", default="approx", help="Hugging Face tokenizer name (default: built-in approximation)")
        p.add_argument("--rate", type=float, default=2.0, help="req/s for requests without a 't'")
        p.add_argument("--json", help="write results to this file")

    def model_args(p, engine_default="block"):
        p.add_argument("--model", default="llama-3.1-8b", help=f"preset ({', '.join(PRESETS)}), config.json, or HF id")
        p.add_argument("--vram-gb", type=float, default=80)
        p.add_argument("--gpu-util", type=float, default=0.9)
        p.add_argument("--kv-dtype", default="bf16", help="bf16, fp16, fp8 (comma list to compare)")
        p.add_argument("--weight-dtype", default="bf16")
        p.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs per replica")
        p.add_argument("--reserve-gb", type=float, default=1.5, help="activations / CUDA graphs per GPU")
        p.add_argument("--block-size", type=int, default=16)
        p.add_argument("--kv-tokens", type=int, help="override KV capacity in tokens (e.g. from vLLM's startup log)")
        p.add_argument("--cpu-gb", type=float, default=0, help="CPU offload tier for evicted blocks (block engine)")
        p.add_argument("--engine", default=engine_default, help="block, radix (simulate takes a comma list)")
        p.add_argument("--prefill-tps", type=float, default=12000)
        p.add_argument("--decode-tps", type=float, default=40)
        p.add_argument("--base-ms", type=float, default=15)

    p = sub.add_parser("demo", help="write a synthetic agent trace with typical cache-busters")
    p.add_argument("out", nargs="?", default="trace.jsonl")
    p.add_argument("--sessions", type=int, default=30)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("kv-math", help="KV bytes per token and how many tokens fit in VRAM")
    model_args(p)
    p.set_defaults(fn=cmd_kv_math)

    p = sub.add_parser("simulate", help="hit rate, recomputed prefill, eviction and TTFT")
    trace_args(p), model_args(p, "block,radix")
    p.add_argument("--min-hit-rate", type=float, help="exit 1 below this (for CI)")
    p.set_defaults(fn=cmd_simulate)

    p = sub.add_parser("buster-diff", help="where and why consecutive requests stop sharing a prefix")
    trace_args(p)
    p.add_argument("--top", type=int, default=6)
    p.set_defaults(fn=cmd_buster_diff)

    p = sub.add_parser("layout-check", help="volatile segments ahead of reusable ones, and the gain from moving them")
    trace_args(p), model_args(p)
    p.add_argument("--write", help="write the reordered trace here")
    p.add_argument("--strict", action="store_true", help="exit 1 when there are findings")
    p.set_defaults(fn=cmd_layout_check)

    p = sub.add_parser("route-sim", help="compare routing policies across N replicas")
    trace_args(p), model_args(p)
    p.add_argument("--replicas", type=int, default=4)
    p.add_argument("--policy", default="all", help="all, or a comma list of round-robin, least-loaded, prefix-aware, session-affinity")
    p.set_defaults(fn=cmd_route_sim)

    p = sub.add_parser("calibrate", help="replay against a real vLLM server and compare hit rates")
    trace_args(p), model_args(p)
    p.add_argument("--endpoint", required=True, help="e.g. http://localhost:8000")
    p.add_argument("--served-model", required=True, help="model name the server exposes")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--max-output", type=int, default=256)
    p.set_defaults(fn=cmd_calibrate)

    a = ap.parse_args(argv)
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
