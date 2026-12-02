import asyncio
import json

import httpx

from kv_trace.analysis.calibrate import measure, parse_metrics


def test_parse_metrics():
    text = ('# HELP x\nvllm:prefix_cache_queries_total{engine="0",model_name="m"} 1200.0\n'
            'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 300.0\nvllm:other 5\n')
    assert parse_metrics(text) == {"queries": 1200.0, "hits": 300.0}


def test_measure_against_fake_server(make_req):
    state = {"q": 0, "h": 0, "seen": []}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(200, text=f"vllm:prefix_cache_queries_total {state['q']}\nvllm:prefix_cache_hits_total {state['h']}\n")
        body = json.loads(request.content)
        state["seen"].append(body)
        state["q"] += len(body["prompt"])
        state["h"] += len(body["prompt"]) // 2
        return httpx.Response(200, json={"choices": [{"text": "x"}]})

    reqs = [make_req(range(100), id="a", t=0), make_req(range(200), id="b", t=1)]
    m = asyncio.run(measure(reqs, "http://x:8000/v1", "m", transport=httpx.MockTransport(handler)))
    assert m["queried_tokens"] == 300 and m["hit_tokens"] == 150 and m["hit_rate"] == 0.5
    assert state["seen"][0]["prompt"] == list(range(100)) and state["seen"][0]["ignore_eos"] is True
