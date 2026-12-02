"""vLLM-style paged prefix cache.

- The prompt is cut into fixed blocks; only *full* blocks are cacheable.
- Each block's key hashes its tokens together with the previous block's key, so one changed token
  invalidates its block and every block after it. LoRA id and cache salt seed the chain.
- A hit may cover at most prompt_len - 1 tokens (the last token is always recomputed), in whole
  blocks.
- Blocks in use by running requests are pinned. Freed blocks go to an LRU free queue, in reverse
  order so a sequence's tail is evicted before its head; taking a block from the queue evicts
  whatever it cached. Uncached free blocks are reused first.
- Optional CPU tier: evicted blocks are kept in host memory (LRU) and loaded back on a hit.
"""

from __future__ import annotations

from collections import OrderedDict

from ..core.schema import Request
from .base import Admission


def block_hashes(req: Request, block_size: int) -> list[int]:
    h = hash(("seed", req.lora, req.cache_salt))
    out = []
    toks = req.tokens
    for i in range(0, len(toks) - block_size + 1, block_size):
        h = hash((h, tuple(toks[i:i + block_size])))
        out.append(h)
    return out


class BlockCache:
    name = "block"

    def __init__(self, num_blocks: int, block_size: int = 16, cpu_blocks: int = 0):
        if num_blocks <= 0:
            raise ValueError("no KV blocks: the model does not fit in this VRAM budget")
        self.block_size, self.num_blocks, self.cpu_blocks = block_size, num_blocks, cpu_blocks
        self.capacity_tokens = num_blocks * block_size
        self.free: OrderedDict[int, None] = OrderedDict((b, None) for b in range(num_blocks))
        self.ref = [0] * num_blocks
        self.block_hash: dict[int, int] = {}
        self.hash_block: dict[int, int] = {}
        self.cpu: OrderedDict[int, None] = OrderedDict()
        self.evicted_tokens = 0

    def _hits(self, hashes: list[int], prompt_len: int) -> tuple[int, int]:
        usable = (prompt_len - 1) // self.block_size
        gpu = 0
        while gpu < min(usable, len(hashes)) and hashes[gpu] in self.hash_block:
            gpu += 1
        cpu = 0
        while gpu + cpu < min(usable, len(hashes)) and hashes[gpu + cpu] in self.cpu:
            cpu += 1
        return gpu, cpu

    def peek(self, req: Request) -> int:
        g, c = self._hits(block_hashes(req, self.block_size), req.prompt_len)
        return (g + c) * self.block_size

    def fits_ever(self, req: Request) -> bool:
        return -(-(req.prompt_len + req.output_tokens) // self.block_size) <= self.num_blocks

    def admit(self, req: Request, now: float) -> Admission | None:
        B = self.block_size
        hashes = block_hashes(req, B)
        gpu, cpu = self._hits(hashes, req.prompt_len)
        total = -(-(req.prompt_len + req.output_tokens) // B)
        hit_blocks = [self.hash_block[h] for h in hashes[:gpu]]
        reclaimed = sum(1 for b in hit_blocks if self.ref[b] == 0)
        if total - gpu > len(self.free) - reclaimed:
            return None
        for b in hit_blocks:
            if self.ref[b] == 0:
                del self.free[b]
            self.ref[b] += 1
        blocks = list(hit_blocks)
        for i in range(gpu, total):
            b, _ = self.free.popitem(last=False)
            old = self.block_hash.pop(b, None)
            if old is not None:
                del self.hash_block[old]
                self.evicted_tokens += B
                if self.cpu_blocks:
                    self.cpu[old] = None
                    self.cpu.move_to_end(old)
                    while len(self.cpu) > self.cpu_blocks:
                        self.cpu.popitem(last=False)
            self.ref[b] = 1
            if i < len(hashes) and hashes[i] not in self.hash_block:  # full prompt block: cache it
                self.block_hash[b] = hashes[i]
                self.hash_block[hashes[i]] = b
            blocks.append(b)
        return Admission(blocks, req.prompt_len, gpu * B, cpu * B)

    def finish(self, adm: Admission, now: float) -> None:
        for b in reversed(adm.handle):
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free[b] = None
                if b not in self.block_hash:
                    self.free.move_to_end(b, last=False)  # nothing cached: reuse first

    @property
    def cached_tokens(self) -> int:
        return len(self.hash_block) * self.block_size
