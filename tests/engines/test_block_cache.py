from kv_trace.engines import BlockCache


def test_hits_are_whole_blocks_and_never_the_last_token(make_req):
    c = BlockCache(100, 16)
    a = c.admit(make_req(range(100)), 0)
    assert a.hit_tokens == 0 and a.computed_tokens == 100
    c.finish(a, 1)
    assert c.admit(make_req(range(120)), 2).hit_tokens == 96          # 6 full blocks
    c2 = BlockCache(100, 16)
    c2.finish(c2.admit(make_req(range(96)), 0), 1)
    assert c2.admit(make_req(range(96)), 2).hit_tokens == 80          # identical: last block recomputed


def test_one_changed_token_invalidates_the_rest(make_req):
    c = BlockCache(100, 16)
    c.finish(c.admit(make_req(range(200)), 0), 1)
    toks = list(range(200))
    toks[50] = -1
    assert c.peek(make_req(toks)) == 48
    assert c.peek(make_req(range(200), lora="other")) == 0


def test_running_blocks_are_pinned(make_req):
    c = BlockCache(10, 16)                         # 160 tokens
    a = c.admit(make_req(range(100), out=10), 0)   # 7 blocks pinned
    assert c.admit(make_req(range(1000, 1100), out=10), 0) is None
    c.finish(a, 1)
    assert c.admit(make_req(range(1000, 1100), out=10), 1) is not None


def test_lru_evicts_tail_first(make_req):
    c = BlockCache(8, 16)
    c.finish(c.admit(make_req(range(64), out=0), 0), 1)        # 4 cached blocks, 4 never-used blocks
    c.finish(c.admit(make_req(range(500, 580), out=0), 2), 3)  # needs 5: 4 unused + evicts 1 (tail of first)
    assert c.evicted_tokens == 16
    assert c.peek(make_req(range(64))) == 48                   # head 3 blocks survive


def test_cpu_tier_serves_evicted_blocks(make_req):
    c = BlockCache(5, 16, cpu_blocks=10)
    c.finish(c.admit(make_req(range(64), out=0), 0), 1)
    c.finish(c.admit(make_req(range(500, 580), out=0), 2), 3)   # evicts all of the first request
    a = c.admit(make_req(range(64), out=0), 4)
    assert a.hit_tokens + a.offload_tokens == 48 and a.offload_tokens > 0
