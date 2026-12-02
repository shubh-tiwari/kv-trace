"""SGLang-style radix prefix cache (RadixAttention): token-granularity matching in a radix tree,
node splitting on partial matches, and LRU eviction of unlocked leaves. Running requests lock the
path they matched. Capacity is counted in tokens (page size 1)."""

from __future__ import annotations

from ..core.schema import Request
from .base import Admission


class Node:
    __slots__ = ("key", "children", "parent", "lock", "last")

    def __init__(self, key: tuple[int, ...] = (), parent: "Node | None" = None):
        self.key, self.parent = key, parent
        self.children: dict[int, Node] = {}
        self.lock = 0
        self.last = 0.0


def _common(a: tuple[int, ...], b, start: int) -> int:
    n = 0
    while n < len(a) and start + n < len(b) and a[n] == b[start + n]:
        n += 1
    return n


class RadixCache:
    name = "radix"

    def __init__(self, capacity_tokens: int):
        self.capacity_tokens = capacity_tokens
        self.root = Node()
        self.tree_tokens = 0
        self.in_flight = 0
        self.evicted_tokens = 0

    @staticmethod
    def _seq(req: Request) -> tuple:
        # LoRA / salt partition the tree like they partition vLLM's hash chain
        return ((("lora", req.lora, req.cache_salt),) if req.lora or req.cache_salt else ()) + tuple(req.tokens)

    def _match(self, seq: tuple, split: bool) -> tuple[Node, int]:
        node, i = self.root, 0
        while i < len(seq):
            child = node.children.get(seq[i])
            if child is None:
                break
            n = _common(child.key, seq, i)
            if n < len(child.key):
                if split and n > 0:
                    node = self._split(child, n)
                i += n  # a partial edge still counts; only a split makes it lockable
                break
            i += n
            node = child
        return node, i

    def _split(self, child: Node, n: int) -> Node:
        mid = Node(child.key[:n], child.parent)
        mid.lock, mid.last = child.lock, child.last
        child.parent.children[mid.key[0]] = mid
        child.key = child.key[n:]
        child.parent = mid
        mid.children[child.key[0]] = child
        return mid

    def peek(self, req: Request) -> int:
        seq = self._seq(req)
        _, m = self._match(seq, split=False)
        return max(0, min(m - (len(seq) - req.prompt_len), req.prompt_len - 1))

    def fits_ever(self, req: Request) -> bool:
        return req.prompt_len + req.output_tokens <= self.capacity_tokens

    def _path(self, node: Node) -> list[Node]:
        out = []
        while node is not None and node is not self.root:
            out.append(node)
            node = node.parent
        return out

    def _evict(self, need: int) -> bool:
        while self.capacity_tokens - self.tree_tokens - self.in_flight < need:
            leaves = []
            stack = [self.root]
            while stack:
                n = stack.pop()
                if n.children:
                    stack.extend(n.children.values())
                elif n is not self.root and n.lock == 0:
                    leaves.append(n)
            if not leaves:
                return False
            victim = min(leaves, key=lambda n: n.last)
            del victim.parent.children[victim.key[0]]
            self.tree_tokens -= len(victim.key)
            self.evicted_tokens += len(victim.key)
        return True

    def admit(self, req: Request, now: float) -> Admission | None:
        """The prompt goes into the tree right away (as after prefill, so concurrent requests can
        share it) and its path stays locked until the request finishes; output tokens are held
        outside the tree."""
        seq = self._seq(req)
        extra = len(seq) - req.prompt_len
        node, m = self._match(seq, split=True)
        hit = max(0, min(m - extra, req.prompt_len - 1))
        path = self._path(node)
        for n in path:
            n.lock += 1
        ok = self._evict((len(seq) - m) + req.output_tokens)
        for n in path:
            n.lock -= 1
        if not ok:
            return None
        leaf = self._insert(seq, now)
        held = self._path(leaf)
        for n in held:
            n.lock += 1
        self.in_flight += req.output_tokens
        return Admission((held, req.output_tokens), req.prompt_len, hit)

    def finish(self, adm: Admission, now: float) -> None:
        held, out = adm.handle
        for n in held:
            n.lock -= 1
            n.last = now
        self.in_flight -= out

    def _insert(self, seq: tuple, now: float) -> Node:
        node, i = self.root, 0
        node.last = now
        while i < len(seq):
            child = node.children.get(seq[i])
            if child is None:
                new = Node(tuple(seq[i:]), node)
                new.last = now
                node.children[seq[i]] = new
                self.tree_tokens += len(new.key)
                return new
            n = _common(child.key, seq, i)
            if n < len(child.key):
                child = self._split(child, n)
            child.last = now
            i += n
            node = child
        return node

    @property
    def cached_tokens(self) -> int:
        return self.tree_tokens
