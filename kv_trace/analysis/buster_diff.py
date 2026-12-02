"""Find where consecutive requests stop sharing a prefix, and why.

Within a session every request should extend the previous one, so all of the previous prompt is
reusable. Wherever the longest common prefix (LCP) stops short of that, the tokens after it are
recomputed. We name the segment it happened in and guess the cause from what changed there."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from ..core.schema import Request

TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{1,2}:\d{2}|\b\d{1,2}:\d{2}(:\d{2})?\b|\b\d{10,13}\b|"
                       r"\b(mon|tue|wed|thu|fri|sat|sun)[a-z]*,? \d{1,2}\b", re.I)
DYN_ID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-|\b(req|trace|session|run|msg|id)[_-]?[0-9a-z]{6,}\b|\b[0-9a-f]{16,}\b", re.I)


@dataclass
class Divergence:
    session: str
    prev_id: str
    cur_id: str
    lcp: int
    prev_len: int
    segment: int
    role: str
    kind: str
    cause: str
    detail: str

    @property
    def lost_tokens(self) -> int:
        return max(0, self.prev_len - self.lcp)

    @property
    def expected(self) -> bool:
        """Divergence inside volatile content placed after all history: the intended layout."""
        return self.cause == "volatile tail"


def lcp(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _tool_names(text: str) -> list[str] | None:
    try:
        v = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    items = v if isinstance(v, list) else v.get("tools") if isinstance(v, dict) else None
    if not isinstance(items, list):
        return None
    names = []
    for t in items:
        if isinstance(t, dict):
            names.append(t.get("name") or (t.get("function") or {}).get("name") or json.dumps(t, sort_keys=True)[:40])
    return names


def _window(text: str, i: int, w: int = 40) -> str:
    return text[max(0, i - w): i + w].replace("\n", "⏎")


def classify(prev: Request, cur: Request, idx: int) -> tuple[str, str]:
    """(cause, detail) for the first diverging segment index in `prev`."""
    if idx >= len(prev.segments) or idx >= len(cur.segments):
        return "truncated", "the new request is shorter than the previous one"
    a, b = prev.segments[idx], cur.segments[idx]
    if prev.lora != cur.lora or prev.cache_salt != cur.cache_salt:
        return "lora/salt changed", f"lora {prev.lora!r} → {cur.lora!r}, salt {prev.cache_salt!r} → {cur.cache_salt!r}"
    if (a.role, a.kind) != (b.role, b.kind):
        later = [(s.role, s.kind) for s in prev.segments[idx:]]
        if (a.role, a.kind) in [(s.role, s.kind) for s in cur.segments[idx + 1:]]:
            return "segment inserted", f"new {b.kind!r} ({b.role}) inserted before {a.kind!r}"
        if (b.role, b.kind) in later:
            return "segment removed", f"{a.kind!r} ({a.role}) no longer present"
        return "segments reordered", f"{a.kind!r} → {b.kind!r} at position {idx}"
    if a.image is not None or b.image is not None:
        return "image changed", f"{a.image} → {b.image}"
    na, nb = _tool_names(a.text), _tool_names(b.text)
    if na is not None and nb is not None:
        if na != nb and sorted(na) == sorted(nb):
            return "tool order", f"same {len(na)} tools, different order: {na[:3]} vs {nb[:3]}"
        if na == nb:
            return "unsorted JSON keys", "same tools, but keys or whitespace serialized differently"
        return "tool set changed", f"added {sorted(set(nb) - set(na))[:3]}, removed {sorted(set(na) - set(nb))[:3]}"
    ta, tb = a.text, b.text
    i = 0
    while i < min(len(ta), len(tb)) and ta[i] == tb[i]:
        i += 1
    wa, wb = _window(ta, i), _window(tb, i)
    if ta.split() == tb.split():
        return "whitespace", f"{wa!r} vs {wb!r}"
    line_a = ta[ta.rfind("\n", 0, i) + 1: (ta.find("\n", i) + 1 or len(ta) + 1) - 1]
    line_b = tb[tb.rfind("\n", 0, i) + 1: (tb.find("\n", i) + 1 or len(tb) + 1) - 1]
    if TIMESTAMP.search(line_a) and TIMESTAMP.search(line_b):
        return "timestamp", f"{line_a.strip()[:60]!r} → {line_b.strip()[:60]!r}"
    if DYN_ID.search(line_a) and DYN_ID.search(line_b):
        return "dynamic id", f"{line_a.strip()[:60]!r} → {line_b.strip()[:60]!r}"
    return "content changed", f"{wa!r} → {wb!r}"


def session_divergences(reqs: list[Request]) -> list[Divergence]:
    by_session: dict[str, list[Request]] = defaultdict(list)
    for r in sorted(reqs, key=lambda r: (r.t or 0.0)):
        by_session[r.session].append(r)
    out = []
    for sid, rs in by_session.items():
        for prev, cur in zip(rs, rs[1:]):
            n = lcp(prev.tokens, cur.tokens)
            if n >= prev.prompt_len:
                continue
            idx = prev.segment_at(n)
            last_hist = max((i for i, s in enumerate(prev.segments) if s.is_history), default=-1)
            if idx > last_hist and last_hist >= 0:
                cause, detail = "volatile tail", "changes after the last history turn; only the tail is recomputed"
            else:
                cause, detail = classify(prev, cur, idx)
            seg = prev.segments[idx]
            out.append(Divergence(sid, prev.id, cur.id, n, prev.prompt_len, idx, seg.role, seg.kind, cause, detail))
    return out


def summarize(divs: list[Divergence]) -> list[dict]:
    """Lost tokens grouped by (cause, segment kind), worst first."""
    lost: Counter = Counter()
    count: Counter = Counter()
    example: dict = {}
    for d in divs:
        k = (d.cause, d.kind)
        lost[k] += d.lost_tokens
        count[k] += 1
        example.setdefault(k, d)
    return [{"cause": c, "kind": k, "requests": count[(c, k)], "lost_tokens": lost[(c, k)],
             "example": f"{example[(c, k)].prev_id} → {example[(c, k)].cur_id}: {example[(c, k)].detail}"}
            for (c, k), _ in lost.most_common()]
