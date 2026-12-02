import json

import pytest

from kv_trace.cli import main


def run(args):
    with pytest.raises(SystemExit) as e:
        main(args)
    return e.value.code


def test_end_to_end(tmp_path, capsys):
    t = str(tmp_path / "t.jsonl")
    assert run(["demo", t, "--sessions", "8"]) == 0
    assert run(["simulate", t, "--vram-gb", "24", "--json", str(tmp_path / "s.json")]) == 0
    rows = json.loads((tmp_path / "s.json").read_text())
    assert {r["engine"] for r in rows} == {"block", "radix"}
    assert run(["simulate", t, "--vram-gb", "24", "--engine", "block", "--min-hit-rate", "0.99"]) == 1
    assert run(["buster-diff", t]) == 0
    assert "timestamp" in capsys.readouterr().out
    assert run(["layout-check", t, "--vram-gb", "24", "--strict", "--write", str(tmp_path / "f.jsonl")]) == 1
    assert run(["layout-check", str(tmp_path / "f.jsonl"), "--strict"]) == 0
    assert run(["route-sim", t, "--replicas", "2", "--policy", "round-robin,prefix-aware"]) == 0
    assert run(["kv-math", "--model", "qwen2.5-7b", "--kv-dtype", "bf16,fp8"]) == 0
