import pytest

from kv_trace.core.schema import Request, Segment
from kv_trace.core.tokenize import tokenize_trace
from kv_trace.synthetic.generate import generate


def req(tokens, id="r", session="s", t=0.0, out=16, lora=None):
    r = Request(id, session, [Segment("user", "text", "")], t, out, lora=lora)
    r.tokens = list(tokens)
    r.bounds = [(0, len(r.tokens))]
    return r


@pytest.fixture
def make_req():
    return req


@pytest.fixture(scope="session")
def demo():
    from kv_trace.core.tokenize import approx_tokenizer
    reqs = generate(sessions=12, seed=3)
    tokenize_trace(reqs, approx_tokenizer)
    return reqs
