#!/usr/bin/env python3
"""
Verification and throughput gate for LoopCD (arXiv:2610.02185) against an OpenAI-compatible
TabbyAPI endpoint exposing /v1/loopcd.

Environment variables:
  TABBY_URL  Base server URL (default: http://localhost:5000)
  MODEL      Model ID (default: Inkling-2-Mini)
"""

import json
import os
import sys
import time
import urllib.request

BASE = os.environ.get("TABBY_URL", "http://localhost:5000").rstrip("/")
MODEL = os.environ.get("MODEL", "Inkling-2-Mini")


def http_json(path: str, payload: dict | None = None, timeout: int = 180) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def set_loopcd(**kwargs) -> dict:
    return http_json("/v1/loopcd", kwargs)


def chat(prompt: str, max_tokens: int = 512, temperature: float = 0.0, seed: int = 42) -> tuple[dict, float]:
    t0 = time.perf_counter()
    resp = http_json(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
        },
    )
    return resp, time.perf_counter() - t0


def extract_text(resp: dict) -> tuple[str, str, int]:
    msg = resp["choices"][0]["message"]
    return (
        msg.get("reasoning_content") or "",
        msg.get("content") or "",
        resp.get("usage", {}).get("completion_tokens", 0),
    )


def main():
    print("=== 1. Inspect /v1/loopcd ===")
    st = http_json("/v1/loopcd")
    print(json.dumps(st, indent=2))
    assert st["model"]["supported"], "Model must report LoopCD supported=True"

    set_loopcd(mode="off", omega=0.0, alpha=0.1, restore_full_passes=True, collect_stats=False, reset_stats=True)
    chat("Say ok.", max_tokens=16)

    print("\n=== 2. Bit-exactness & zero-leakage gate (>300 tokens, MTP active) ===")
    gate_prompt = (
        "Count from 1 to 120 in a numbered list, writing the English word for each number "
        "next to it (e.g., '1. one'). Do not skip any numbers."
    )
    outputs = {}
    for label, cfg in [
        ("off", dict(mode="off", omega=0.0, adaptive=False, alpha=0.1, orthogonal=False, restore_full_passes=True, collect_stats=False, reset_stats=True)),
        ("hidden_w0", dict(mode="hidden", omega=0.0, adaptive=False, alpha=0.1, orthogonal=False, restore_full_passes=True, collect_stats=True, reset_stats=True)),
        ("logits_w0", dict(mode="logits", omega=0.0, adaptive=False, alpha=0.1, orthogonal=False, restore_full_passes=True, collect_stats=True, reset_stats=True)),
    ]:
        set_loopcd(**cfg)
        resp, dt = chat(gate_prompt, max_tokens=360, temperature=0.0)
        r, c, toks = extract_text(resp)
        st = http_json("/v1/loopcd")
        outputs[label] = (r, c)
        print(f"  {label:12s}: {toks:3d} tok in {dt:5.2f}s ({toks/dt:6.1f} tok/s) | steps={st['stats']['steps']} tokens={st['stats']['tokens']}")

    exact_hidden = outputs["off"] == outputs["hidden_w0"]
    exact_logits = outputs["off"] == outputs["logits_w0"]
    print(f"  Exact match off == hidden(w=0): {exact_hidden}")
    print(f"  Exact match off == logits(w=0): {exact_logits}")
    if not exact_hidden or not exact_logits:
        sys.exit(1)

    set_loopcd(mode="off", omega=0.0, adaptive=False, alpha=0.1, orthogonal=False, restore_full_passes=True, collect_stats=False, reset_stats=True)
    print("\nALL TESTS PASSED!")


if __name__ == "__main__":
    main()
