"""Time-aware replay of a trace through one or more simulated workers.

Each worker has a cache engine, a FIFO admission queue and a prefill lane. A request is admitted
when its whole KV footprint (prompt + output) fits; until then it waits, which is how memory
pressure turns into queueing and TTFT. Prefill is compute-bound, so a worker prefills one request
at a time; decode overlaps (continuous batching). Blocks of running requests stay pinned until
the request finishes, so they can't be evicted under it.

    TTFT = queue wait + prefill wait + base + recomputed tokens / prefill rate + CPU-tier load time
"""

from __future__ import annotations

import heapq
import statistics
import zlib
from dataclasses import dataclass, field
from typing import Callable

from ..core.kv_math import ModelSpec
from ..core.schema import Request
from ..engines.base import Admission, Cache

POLICIES = ("round-robin", "least-loaded", "prefix-aware", "session-affinity")


@dataclass
class CostModel:
    base_ms: float = 15.0
    prefill_tps: float = 12000.0       # prompt tokens/s per worker
    decode_tps: float = 40.0           # output tokens/s per request
    load_ms_per_token: float = 0.004   # CPU-tier -> GPU transfer


@dataclass
class RequestResult:
    id: str
    session: str
    worker: int
    prompt_tokens: int
    hit_tokens: int
    offload_tokens: int
    computed_tokens: int
    queue_ms: float
    ttft_ms: float
    rejected: bool = False


@dataclass
class ReplayResult:
    engine: str
    policy: str
    workers: int
    capacity_tokens: int
    results: list[RequestResult] = field(default_factory=list)
    evicted_tokens: int = 0

    @property
    def served(self) -> list[RequestResult]:
        return [r for r in self.results if not r.rejected]

    @property
    def prompt_tokens(self) -> int:
        return sum(r.prompt_tokens for r in self.served)

    @property
    def reused_tokens(self) -> int:
        return sum(r.hit_tokens + r.offload_tokens for r in self.served)

    @property
    def computed_tokens(self) -> int:
        return sum(r.computed_tokens for r in self.served)

    @property
    def hit_rate(self) -> float:
        return self.reused_tokens / self.prompt_tokens if self.prompt_tokens else 0.0

    def ttft(self, q: float) -> float:
        xs = sorted(r.ttft_ms for r in self.served)
        return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else 0.0

    @property
    def queue_p95(self) -> float:
        xs = sorted(r.queue_ms for r in self.served)
        return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))] if xs else 0.0

    @property
    def rejected(self) -> int:
        return sum(r.rejected for r in self.results)

    def prefill_tflops_saved(self, spec: ModelSpec) -> float:
        return spec.prefill_flops(self.reused_tokens) / 1e12

    def summary(self, spec: ModelSpec | None = None) -> dict:
        d = {"engine": self.engine, "policy": self.policy, "workers": self.workers, "requests": len(self.results),
             "rejected": self.rejected, "hit_rate": round(self.hit_rate, 4), "prompt_tokens": self.prompt_tokens,
             "reused_tokens": self.reused_tokens, "computed_tokens": self.computed_tokens,
             "evicted_tokens": self.evicted_tokens, "ttft_p50_ms": round(self.ttft(0.5), 1),
             "ttft_p95_ms": round(self.ttft(0.95), 1), "queue_p95_ms": round(self.queue_p95, 1)}
        if spec:
            d["prefill_tflops_saved"] = round(self.prefill_tflops_saved(spec), 2)
        return d


@dataclass
class _Worker:
    cache: Cache
    queue: list[tuple[Request, float]] = field(default_factory=list)
    active: int = 0
    prefill_free_at: float = 0.0

    @property
    def load(self) -> int:
        return self.active + len(self.queue)


def replay(reqs: list[Request], make_cache: Callable[[], Cache], workers: int = 1, policy: str = "round-robin",
           cost: CostModel | None = None, load_slack: float = 0.25) -> ReplayResult:
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    cost = cost or CostModel()
    ws = [_Worker(make_cache()) for _ in range(workers)]
    out = ReplayResult(ws[0].cache.name, policy, workers, ws[0].cache.capacity_tokens)
    events: list[tuple[float, int, int, Admission]] = []   # (finish time, seq, worker, admission)
    seq = 0
    rr = 0
    by_id: dict[str, RequestResult] = {}

    def start(wi: int, now: float) -> None:
        nonlocal seq
        w = ws[wi]
        while w.queue:
            req, arrived = w.queue[0]
            adm = w.cache.admit(req, now)
            if adm is None:
                return
            w.queue.pop(0)
            w.active += 1
            prefill_start = max(now, w.prefill_free_at)
            prefill_s = (cost.base_ms + adm.computed_tokens / cost.prefill_tps * 1000
                         + adm.offload_tokens * cost.load_ms_per_token) / 1000
            w.prefill_free_at = prefill_start + prefill_s
            first_token = prefill_start + prefill_s
            done = first_token + req.output_tokens / cost.decode_tps
            r = RequestResult(req.id, req.session, wi, adm.prompt_tokens, adm.hit_tokens, adm.offload_tokens,
                              adm.computed_tokens, (now - arrived) * 1000, (first_token - arrived) * 1000)
            out.results.append(r)
            by_id[req.id] = r
            seq += 1
            heapq.heappush(events, (done, seq, wi, adm))

    def drain(until: float) -> None:
        while events and events[0][0] <= until:
            t, _, wi, adm = heapq.heappop(events)
            ws[wi].cache.finish(adm, t)
            ws[wi].active -= 1
            start(wi, t)

    def pick(req: Request) -> int:
        nonlocal rr
        if req.worker_hint is not None:
            return req.worker_hint % workers
        if policy == "round-robin" or workers == 1:
            rr += 1
            return (rr - 1) % workers
        if policy == "least-loaded":
            return min(range(workers), key=lambda i: (ws[i].load, i))
        if policy == "session-affinity":
            return zlib.crc32(req.session.encode()) % workers
        # prefix-aware: longest reusable prefix among workers that aren't overloaded
        lo = min(w.load for w in ws)
        ok = [i for i in range(workers) if ws[i].load <= lo + max(2, load_slack * statistics.mean(w.load for w in ws))]
        return max(ok, key=lambda i: (ws[i].cache.peek(req), -ws[i].load, -i))

    for req in sorted(reqs, key=lambda r: (r.t or 0.0)):
        now = req.t or 0.0
        drain(now)
        wi = pick(req)
        if not ws[wi].cache.fits_ever(req):
            out.results.append(RequestResult(req.id, req.session, wi, req.prompt_len, 0, 0, 0, 0, 0, rejected=True))
            continue
        ws[wi].queue.append((req, now))
        start(wi, now)
    drain(float("inf"))
    out.evicted_tokens = sum(w.cache.evicted_tokens for w in ws)
    return out
