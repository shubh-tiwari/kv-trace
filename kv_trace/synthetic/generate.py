"""A travel-agent workload with the usual cache-busters, so every command has something to find:

- a timestamp line right after the system prompt (most sessions)
- a per-user profile placed before the static tool definitions
- tool definitions re-serialized in a different order on every call (some sessions)
- retrieved memory injected before the conversation history, different on every call
- a vision step (same boarding-pass image re-sent) and a LoRA adapter in a few sessions

All names and data are made up."""

from __future__ import annotations

import json
import random

from ..core.schema import Request, Segment

WORDS = ("itinerary fare cabin baggage layover visa transit refund policy loyalty upgrade seat meal "
         "airport terminal gate connection booking change cancel hotel checkin checkout rate night "
         "breakfast distance review budget traveler passport insurance currency weather season").split()
CITIES = ["DEL", "BOM", "BLR", "NRT", "SIN", "DXB", "LHR", "CDG", "JFK", "SYD", "BKK", "HKG"]
TOOLS = ["search_flights", "search_hotels", "get_booking", "hold_fare", "check_visa", "convert_currency",
         "weather_forecast", "seat_map"]


def _text(rng: random.Random, words: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(words)) + "."


def _tool(name: str, rng: random.Random) -> dict:
    return {"name": name, "description": f"{name.replace('_', ' ')}: " + _text(rng, 30),
            "input_schema": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                             "required": ["query"]}}


def generate(sessions: int = 30, seed: int = 7, rate: float = 0.25) -> list[Request]:
    rng = random.Random(seed)
    static_rng = random.Random(0)
    system = "You are a travel-planning agent for a booking company. " + " ".join(_text(static_rng, 24) for _ in range(14))
    tools = [_tool(n, static_rng) for n in TOOLS]
    reqs: list[Request] = []
    t0 = 0.0
    for s in range(sessions):
        t0 += rng.expovariate(rate)
        sid = f"sess_{s:03d}"
        timestamp = rng.random() < 0.7
        shuffle_tools = rng.random() < 0.3
        memory = rng.random() < 0.5
        vision = rng.random() < 0.2
        lora = "travel-ft-v2" if rng.random() < 0.15 else None
        profile = f"Traveler profile: home airport {rng.choice(CITIES)}, prefers {rng.choice(['aisle', 'window'])} seats, " \
                  f"loyalty tier {rng.choice(['silver', 'gold', 'none'])}. " + _text(rng, 20)
        history: list[Segment] = []
        if vision:
            history.append(Segment("user", "image", image=f"sha256:{rng.getrandbits(64):016x}", image_tokens=576))
        history.append(Segment("user", "turn_input", f"Plan a trip from {rng.choice(CITIES)} to {rng.choice(CITIES)}. " + _text(rng, 25)))
        t = t0
        for step in range(rng.randint(4, 7)):
            segs = [Segment("system", "static_prompt", system)]
            if timestamp:
                segs.append(Segment("system", "dynamic_meta", f"Current time: 2026-12-02T{10 + int(t) // 3600 % 12:02d}:"
                                                                f"{int(t) // 60 % 60:02d}:{int(t) % 60:02d}Z"))
            segs.append(Segment("system", "user_profile", profile))
            order = tools[:]
            if shuffle_tools:
                rng.shuffle(order)
            segs.append(Segment("tools", "tool_defs", json.dumps(order)))
            if memory:
                segs.append(Segment("system", "memory", "Relevant notes: " + _text(rng, 40)))
            segs += history
            out = rng.randint(60, 250)
            reqs.append(Request(f"{sid}_r{step}", sid, segs, round(t, 3), out, lora=lora))
            call = rng.choice(TOOLS)
            history = history + [Segment("assistant", "tool_call", f"Calling {call}. " + _text(rng, out // 2)),
                                 Segment("tool", "tool_result", json.dumps({"results": [_text(rng, 18) for _ in range(rng.randint(3, 12))]}))]
            t += rng.uniform(3, 9)
    return sorted(reqs, key=lambda r: r.t)
