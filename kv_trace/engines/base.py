from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ..core.schema import Request


@dataclass
class Admission:
    handle: Any
    prompt_tokens: int
    hit_tokens: int          # reused from GPU cache
    offload_tokens: int = 0  # reused from the CPU tier (loaded, not recomputed)

    @property
    def computed_tokens(self) -> int:
        return self.prompt_tokens - self.hit_tokens - self.offload_tokens


class Cache(Protocol):
    name: str
    capacity_tokens: int
    evicted_tokens: int

    def peek(self, req: Request) -> int:
        """Reusable prompt tokens right now, without side effects (used by prefix-aware routing)."""

    def admit(self, req: Request, now: float) -> Admission | None:
        """Reserve memory for the whole request (prompt + output); None if it doesn't fit yet."""

    def finish(self, adm: Admission, now: float) -> None:
        """Release the request; its prompt stays cached until evicted."""

    def fits_ever(self, req: Request) -> bool: ...
