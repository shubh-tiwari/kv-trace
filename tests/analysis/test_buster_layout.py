import json

from kv_trace.analysis.buster_diff import classify, session_divergences, summarize
from kv_trace.analysis.layout import canonical, classify_slots, lint, reorder, unstable_serialization
from kv_trace.analysis.replay import replay
from kv_trace.core.schema import Request, Segment
from kv_trace.core.tokenize import approx_tokenizer, tokenize_trace
from kv_trace.engines import BlockCache

TOOLS = [{"name": "a", "x": 1}, {"name": "b", "x": 2}]


def pair(seg_a, seg_b, **kw):
    a = Request("1", "s", [Segment("system", "p", "sys")] + seg_a + [Segment("user", "turn_input", "hi")])
    b = Request("2", "s", [Segment("system", "p", "sys")] + seg_b + [Segment("user", "turn_input", "hi")], **kw)
    tokenize_trace([a, b], approx_tokenizer)
    return a, b


def test_causes():
    a, b = pair([Segment("system", "meta", "Current time: 2026-12-02T10:01:00Z")],
                [Segment("system", "meta", "Current time: 2026-12-02T10:02:00Z")])
    assert classify(a, b, 1)[0] == "timestamp"
    a, b = pair([Segment("tools", "tool_defs", json.dumps(TOOLS))], [Segment("tools", "tool_defs", json.dumps(TOOLS[::-1]))])
    assert classify(a, b, 1)[0] == "tool order"
    a, b = pair([Segment("tools", "tool_defs", json.dumps(TOOLS))],
                [Segment("tools", "tool_defs", json.dumps(TOOLS, sort_keys=True, indent=1))])
    assert classify(a, b, 1)[0] == "unsorted JSON keys"
    a, b = pair([], [Segment("system", "memory", "notes")])
    assert classify(a, b, 1)[0] == "segment inserted"
    a, b = pair([Segment("system", "meta", "trace id req_8f3a9c21")], [Segment("system", "meta", "trace id req_77d0e1b4")])
    assert classify(a, b, 1)[0] == "dynamic id"
    a, b = pair([Segment("system", "meta", "a  b")], [Segment("system", "meta", "a b")])
    assert classify(a, b, 1)[0] == "whitespace"
    a, b = pair([], [], lora="x")
    assert classify(a, b, 0)[0] == "lora/salt changed"


def test_demo_divergences(demo):
    divs = session_divergences(demo)
    causes = {d["cause"] for d in summarize(divs)}
    assert {"timestamp", "tool order"} <= causes
    assert all(d.lost_tokens > 0 for d in divs)


def test_layout_fix_raises_hit_rate(demo):
    classes = classify_slots(demo)
    assert classes[("system", "static_prompt", 0)] == "static"
    assert classes[("system", "user_profile", 0)] == "session"
    assert classes[("system", "dynamic_meta", 0)] == "volatile"
    assert classes[("tools", "tool_defs", 0)] == "static"         # same tools once sorted
    assert unstable_serialization(demo)
    assert lint(demo, classes)
    fixed = reorder(demo, classes)
    tokenize_trace(fixed, approx_tokenizer)
    assert not lint(fixed) and not unstable_serialization(fixed)
    before = replay(demo, lambda: BlockCache(20000, 16))
    after = replay(fixed, lambda: BlockCache(20000, 16))
    assert after.hit_rate > before.hit_rate + 0.3
    assert not [d for d in session_divergences(fixed) if not d.expected]


def test_canonical():
    assert canonical(json.dumps(TOOLS)) == canonical(json.dumps(TOOLS[::-1]))
    assert canonical("not json") is None and canonical('{"a": 1}') is None
