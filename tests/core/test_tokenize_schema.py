from kv_trace.core.schema import Request, Segment, dump_trace, load_trace
from kv_trace.core.tokenize import approx_tokenizer, tokenize_trace


def test_approx_tokenizer_is_stable():
    a = approx_tokenizer("Current time: 10:01 search_flights")
    assert a == approx_tokenizer("Current time: 10:01 search_flights")
    assert a != approx_tokenizer("Current time: 10:02 search_flights")
    assert 1.0 < len(approx_tokenizer("the quick brown fox jumps over the lazy dog " * 10)) / 90 < 1.6


def test_bounds_and_images(tmp_path):
    r = Request("r", "s", [Segment("system", "p", "hello world"), Segment("user", "image", image="h1", image_tokens=5),
                           Segment("user", "t", "hi")], 1.0, 10, lora="x")
    r2 = Request("r2", "s", [Segment("system", "p", "hello world"), Segment("user", "image", image="h2", image_tokens=5)])
    tokenize_trace([r, r2], approx_tokenizer)
    assert r.bounds[0][0] == 0 and r.bounds[-1][1] == len(r.tokens) and r.bounds[1][1] - r.bounds[1][0] == 5
    assert r.tokens[r.bounds[1][0]:r.bounds[1][1]] != r2.tokens[r2.bounds[1][0]:r2.bounds[1][1]]
    assert r.segment_at(r.bounds[1][0]) == 1
    dump_trace([r], tmp_path / "t.jsonl")
    back = load_trace(tmp_path / "t.jsonl")[0]
    assert back.lora == "x" and back.segments[1].image == "h1" and back.segments[1].image_tokens == 5
