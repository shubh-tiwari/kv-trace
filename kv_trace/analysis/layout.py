"""Layout lint: classify every non-history segment by how often it changes, flag volatile content
placed ahead of reusable content, and estimate the gain from moving it by replaying a reordered
trace.

  static    identical in every request            -> first
  session   fixed within a session, varies across -> after static
  history   user / assistant / tool turns         -> append-only, original order kept
  volatile  changes between requests of a session -> last
"""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from dataclasses import dataclass

from ..core.schema import Request, Segment

RANK = {"static": 0, "session": 1, "history": 2, "volatile": 3}


def canonical(text: str) -> str | None:
    """Deterministic serialization of a JSON tool list (sorted by name, sorted keys), or None if
    the text isn't one. Lets the linter tell 'reordered tools' from 'different tools'."""
    try:
        v = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if isinstance(v, dict) and isinstance(v.get("tools"), list):
        v = {**v, "tools": sorted(v["tools"], key=lambda t: json.dumps(t, sort_keys=True))}
    elif isinstance(v, list) and all(isinstance(t, dict) for t in v):
        v = sorted(v, key=lambda t: (str(t.get("name") or (t.get("function") or {}).get("name")), json.dumps(t, sort_keys=True)))
    else:
        return None
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def _value(seg: Segment) -> str:
    return seg.image or canonical(seg.text) or seg.text


def slot(seg: Segment, occurrence: int) -> tuple[str, str, int]:
    return (seg.role, seg.kind, occurrence)


def _slots(r: Request) -> list[tuple[tuple[str, str, int], Segment]]:
    seen: dict[tuple[str, str], int] = defaultdict(int)
    out = []
    for s in r.segments:
        k = (s.role, s.kind)
        out.append((slot(s, seen[k]), s))
        seen[k] += 1
    return out


def classify_slots(reqs: list[Request]) -> dict[tuple[str, str, int], str]:
    values: dict[tuple, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    history: set[tuple] = set()
    for r in reqs:
        for k, s in _slots(r):
            if s.is_history:
                history.add(k)
                continue
            values[k][r.session].add(_value(s))
    out = {k: "history" for k in history}
    for k, per_session in values.items():
        if any(len(v) > 1 for v in per_session.values()):
            out[k] = "volatile"
        elif len(set().union(*per_session.values())) == 1 and len(per_session) > 1:
            out[k] = "static"
        elif len(per_session) == 1:
            out[k] = "static" if len(next(iter(per_session.values()))) == 1 else "volatile"
        else:
            out[k] = "session"
    return out


@dataclass
class Finding:
    slot: tuple[str, str, int]
    klass: str
    before: tuple[str, str, int]
    before_klass: str
    requests: int

    def __str__(self) -> str:
        return (f"{self.klass} {self.slot[1]!r} ({self.slot[0]}) sits before {self.before_klass} "
                f"{self.before[1]!r} ({self.before[0]}) in {self.requests} request(s)")


def unstable_serialization(reqs: list[Request]) -> dict[tuple, int]:
    """Slots whose JSON is the same once sorted but serialized differently between requests."""
    raw: dict[tuple, set] = defaultdict(set)
    norm: dict[tuple, set] = defaultdict(set)
    for r in reqs:
        for k, s in _slots(r):
            c = canonical(s.text) if s.image is None else None
            if c is not None:
                raw[(k, r.session)].add(s.text)
                norm[(k, r.session)].add(c)
    out: dict[tuple, int] = defaultdict(int)
    for key, texts in raw.items():
        if len(texts) > 1 and len(norm[key]) == 1:
            out[key[0]] += 1
    return dict(out)


def lint(reqs: list[Request], classes: dict | None = None) -> list[Finding]:
    classes = classes or classify_slots(reqs)
    hits: dict[tuple, int] = defaultdict(int)
    for r in reqs:
        sl = [k for k, _ in _slots(r)]
        for i, k in enumerate(sl):
            later = [j for j in sl[i + 1:] if RANK[classes[j]] < RANK[classes[k]]]
            if later:
                hits[(k, later[0])] += 1
    out = [Finding(k, classes[k], b, classes[b], n) for (k, b), n in hits.items()]
    return sorted(out, key=lambda f: (-RANK[f.klass], -f.requests))


def reorder(reqs: list[Request], classes: dict | None = None) -> list[Request]:
    """Same requests with JSON tool lists serialized deterministically and segments stably sorted
    static -> session -> history -> volatile."""
    classes = classes or classify_slots(reqs)
    out = []
    for r in reqs:
        r2 = copy.copy(r)
        pairs = []
        for k, s in _slots(r):
            c = canonical(s.text) if s.image is None and not s.is_history else None
            pairs.append((k, Segment(s.role, s.kind, c, s.image, s.image_tokens) if c else s))
        r2.segments = [s for _, s in sorted(pairs, key=lambda p: RANK[classes[p[0]]])]
        r2.tokens, r2.bounds = [], []
        out.append(r2)
    return out
