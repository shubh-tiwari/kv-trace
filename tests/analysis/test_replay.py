from kv_trace.analysis.replay import CostModel, replay
from kv_trace.engines import BlockCache, RadixCache


def test_memory_pressure_becomes_queueing(make_req):
    reqs = [make_req(range(i * 1000, i * 1000 + 100), id=f"r{i}", session=f"s{i}", t=0.0, out=100) for i in range(4)]
    r = replay(reqs, lambda: BlockCache(26, 16), cost=CostModel(decode_tps=100))   # 13 blocks each: 2 fit at once
    q = sorted(x.queue_ms for x in r.results)
    assert q[:2] == [0, 0] and q[2] > 900
    big = [make_req(range(10000), id="big")]
    assert replay(big, lambda: BlockCache(26, 16)).rejected == 1


def test_reuse_cuts_ttft(make_req):
    a = make_req(range(4000), id="a", t=0.0)
    b = make_req(list(range(4000)) + [9, 9], id="b", t=10.0)
    r = replay([a, b], lambda: RadixCache(100000))
    assert r.results[1].hit_tokens == 4000 and r.results[1].ttft_ms < r.results[0].ttft_ms / 5


def test_routing_policies_on_demo(demo):
    def mk():
        return BlockCache(4000, 16)
    rr = replay(demo, mk, workers=4, policy="round-robin")
    pa = replay(demo, mk, workers=4, policy="prefix-aware")
    sa = replay(demo, mk, workers=4, policy="session-affinity")
    assert pa.hit_rate > rr.hit_rate and sa.hit_rate > rr.hit_rate
    assert {x.worker for x in pa.results} == {0, 1, 2, 3}       # load cap keeps it spread
