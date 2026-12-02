"""Trace format. One JSON object per line, one model call per object:

    {"request_id": "r1", "session_id": "s1", "t": 12.5, "output_tokens": 180,
     "lora": null, "cache_salt": null,
     "segments": [
        {"role": "system", "kind": "static_prompt", "text": "You are ..."},
        {"role": "tools",  "kind": "tool_defs",     "text": "[{\\"name\\": ...}]"},
        {"role": "user",   "kind": "image", "image": "sha256:ab12...", "tokens": 576},
        {"role": "user",   "kind": "turn_input",    "text": "Find flights ..."}]}

`t` (seconds) and `output_tokens` drive the time-aware replay; both are optional. `lora` and
`cache_salt` enter the cache key the way they do in vLLM: same text, different adapter = miss.
Image segments stand in for their placeholder tokens; the image hash decides reuse.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

HISTORY_ROLES = {"user", "assistant", "tool"}


@dataclass
class Segment:
    role: str
    kind: str
    text: str = ""
    image: str | None = None
    image_tokens: int = 0

    @property
    def is_history(self) -> bool:
        return self.role in HISTORY_ROLES

    def to_json(self) -> dict:
        d = {"role": self.role, "kind": self.kind}
        if self.image is not None:
            d.update(image=self.image, tokens=self.image_tokens)
        else:
            d["text"] = self.text
        return d


@dataclass
class Request:
    id: str
    session: str
    segments: list[Segment]
    t: float | None = None
    output_tokens: int = 128
    lora: str | None = None
    cache_salt: str | None = None
    worker_hint: int | None = None
    tokens: list[int] = field(default_factory=list, repr=False)          # filled by tokenize_trace
    bounds: list[tuple[int, int]] = field(default_factory=list, repr=False)  # token span per segment

    @property
    def prompt_len(self) -> int:
        return len(self.tokens)

    def segment_at(self, token_index: int) -> int:
        for i, (a, b) in enumerate(self.bounds):
            if a <= token_index < b:
                return i
        return len(self.bounds) - 1

    def to_json(self) -> dict:
        d = {"request_id": self.id, "session_id": self.session, "t": self.t, "output_tokens": self.output_tokens,
             "segments": [s.to_json() for s in self.segments]}
        for k in ("lora", "cache_salt", "worker_hint"):
            if getattr(self, k) is not None:
                d[k] = getattr(self, k)
        return d


def parse(d: dict, n: int = 0) -> Request:
    segs = []
    for s in d["segments"]:
        if "image" in s:
            segs.append(Segment(s.get("role", "user"), s.get("kind", "image"), image=str(s["image"]),
                                image_tokens=int(s.get("tokens", 256))))
        else:
            segs.append(Segment(s.get("role", "user"), s.get("kind", s.get("role", "text")), s.get("text", "")))
    return Request(str(d.get("request_id", n)), str(d.get("session_id", d.get("request_id", n))), segs,
                   d.get("t"), int(d.get("output_tokens", 128)), d.get("lora"), d.get("cache_salt"),
                   d.get("worker_hint"))


def load_trace(path: str | Path) -> list[Request]:
    reqs = [parse(json.loads(line), n) for n, line in enumerate(Path(path).read_text().splitlines()) if line.strip()]
    if not reqs:
        raise SystemExit(f"{path}: empty trace")
    return reqs


def dump_trace(reqs: list[Request], path: str | Path) -> None:
    Path(path).write_text("".join(json.dumps(r.to_json(), ensure_ascii=False) + "\n" for r in reqs))


def assign_times(reqs: list[Request], rate: float = 2.0) -> None:
    """Give requests without `t` an arrival time: `rate` requests/s in trace order."""
    for i, r in enumerate(reqs):
        if r.t is None:
            r.t = i / rate
