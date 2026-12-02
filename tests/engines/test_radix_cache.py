from kv_trace.engines import BlockCache, RadixCache


def test_token_granular_hits(make_req):
    r = RadixCache(1000)
    r.finish(r.admit(make_req(range(100)), 0), 1)
    toks = list(range(100))
    toks[50] = -1
    assert r.peek(make_req(toks)) == 50
    b = BlockCache(100, 16)
    b.finish(b.admit(make_req(range(100)), 0), 1)
    assert b.peek(make_req(toks)) == 48
    assert r.peek(make_req(range(100))) == 99   # last token always recomputed


def test_split_keeps_both_branches(make_req):
    r = RadixCache(1000)
    r.finish(r.admit(make_req([1, 2, 3, 4, 5, 6], out=0), 0), 1)
    r.finish(r.admit(make_req([1, 2, 3, 7, 8, 9], out=0), 2), 3)
    assert r.tree_tokens == 9
    assert r.peek(make_req([1, 2, 3, 4, 5, 6, 0])) == 6
    assert r.peek(make_req([1, 2, 3, 7, 8, 9, 0])) == 6
    assert r.peek(make_req([1, 2, 3, 4, 5, 6, 0], lora="x")) == 0


def test_lru_leaf_eviction_and_locks(make_req):
    r = RadixCache(30)
    r.finish(r.admit(make_req(range(10), out=0), 0), 1)
    r.finish(r.admit(make_req(range(100, 110), out=0), 2), 3)
    held = r.admit(make_req(range(100, 112), out=0), 4)       # locks the second branch
    a = r.admit(make_req(range(200, 210), out=0), 5)          # must evict: oldest unlocked is the first
    assert a is not None and r.peek(make_req(range(10))) == 0 and r.peek(make_req(range(100, 111))) == 10
    assert r.admit(make_req(range(300, 330), out=0), 6) is None  # can't evict locked / in-flight
    r.finish(held, 7)
    r.finish(a, 8)


def test_concurrent_requests_share_prefix(make_req):
    r = RadixCache(10000)
    a = r.admit(make_req(range(500), out=50), 0)              # still running
    b = r.admit(make_req(list(range(500)) + [7], out=50), 0)
    assert b.hit_tokens == 500
    r.finish(a, 1)
    r.finish(b, 1)


def test_radix_never_reuses_less_than_blocks(demo):
    from kv_trace.analysis.replay import replay
    blk = replay(demo, lambda: BlockCache(10**6, 16))
    rdx = replay(demo, lambda: RadixCache(16 * 10**6))
    assert rdx.reused_tokens >= blk.reused_tokens
