#!/usr/bin/env python3
"""
High-power sampled math benchmark at native Inkling-2-Mini temperature (temp=1.0, top_p=1.0):
  - Full AIME 2024 (30 problems) + Full AIME 2025 (30 problems) = 60 unique problems
  - k samples per problem per arm (default k=2 -> 120 rollouts per arm, 240 total)
  - Compares Baseline (LoopCD off) vs Adaptive LoopCD-Logits (omega_max=0.8, alpha=0.1)
  - Reports unbiased pass@1, pass@k, paired permutation p-value, bootstrap 95% CI, and token/truncation stats.
"""

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import threading
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
AIME_PATH = os.path.join(HERE, "aime_60.json")
API_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:5000/v1/chat/completions")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
HEADERS = {"Content-Type": "application/json"}
if API_KEY:
    HEADERS["Authorization"] = f"Bearer {API_KEY}"

ARM_MODELS = {
    "baseline": os.environ.get("BASELINE_MODEL", "Inkling-2-Mini"),
    "adaptive_a00": os.environ.get("ADAPTIVE_MODEL", "Inkling-2-Mini-LoopCD-Logits"),
    "adaptive_a01": os.environ.get("ADAPTIVE_MODEL", "Inkling-2-Mini-LoopCD-Logits"),
}


def fetch_rows(dataset: str, config: str, split: str, length: int = 30) -> list[dict]:
    url = (
        f"https://datasets-server.huggingface.co/rows?"
        f"dataset={urllib.parse.quote(dataset)}&config={urllib.parse.quote(config)}"
        f"&split={urllib.parse.quote(split)}&offset=0&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "python"})
    return [r["row"] for r in json.loads(urllib.request.urlopen(req, timeout=30).read())["rows"]]


def normalize_int(s: str | None) -> str | None:
    if not s:
        return None
    s = s.strip().replace(",", "").replace("$", "").replace(" ", "")
    if re.fullmatch(r"[-+]?\d+", s):
        return str(int(s))
    nums = re.findall(r"\d+", s)
    return str(int(nums[-1])) if nums else None


def ensure_dataset() -> list[dict]:
    if os.path.exists(AIME_PATH):
        return json.load(open(AIME_PATH))
    items = []
    a24 = fetch_rows("HuggingFaceH4/aime_2024", "default", "train", 30)
    assert len(a24) == 30
    for i, r in enumerate(a24):
        items.append({
            "id": f"aime24_{i+1:02d}",
            "set": "AIME2024",
            "problem": r["problem"],
            "answer": str(int(str(r["answer"]).strip())),
        })
    a25_1 = fetch_rows("opencompass/AIME2025", "AIME2025-I", "test", 15)
    a25_2 = fetch_rows("opencompass/AIME2025", "AIME2025-II", "test", 15)
    assert len(a25_1) == 15 and len(a25_2) == 15
    for i, r in enumerate(a25_1 + a25_2):
        items.append({
            "id": f"aime25_{i+1:02d}",
            "set": "AIME2025",
            "problem": r["question"],
            "answer": normalize_int(str(r["answer"])),
        })
    with open(AIME_PATH, "w") as f:
        json.dump(items, f, indent=2)
    print(f"Saved {len(items)} AIME 2024+2025 problems to {AIME_PATH}", flush=True)
    return items


def extract_boxed(text: str) -> str | None:
    matches = []
    idx = 0
    while True:
        pos = text.find("\\boxed{", idx)
        if pos == -1:
            break
        depth = 0
        start = pos + 7
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    matches.append(text[start:i].strip())
                    idx = i + 1
                    break
                depth -= 1
        else:
            break
    return matches[-1] if matches else None


def grade_aime(expected: str, content: str, reasoning: str) -> tuple[bool, str | None]:
    pred = normalize_int(extract_boxed(content))
    if pred is None:
        m = re.findall(r"(?:final\s+answer\s*(?:is|:)?|answer\s*(?:is|:))\s*\**(\d+)\**", content, re.I)
        if m:
            pred = str(int(m[-1]))
        else:
            lines = [ln.strip() for ln in content.strip().splitlines() if ln.strip()]
            if lines:
                nums = re.findall(r"\b\d+\b", lines[-1])
                if nums:
                    pred = str(int(nums[-1]))
    if pred is None and reasoning:
        pred = normalize_int(extract_boxed(reasoning))
    return (pred == expected), pred


def run_one(item: dict, sample_idx: int, model_name: str, effort: str, max_tokens: int) -> dict:
    run_key = f"{item['id']}__s{sample_idx}"
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Solve the following math problem. The answer is a non-negative integer.\n\n"
                    f"{item['problem']}\n\n"
                    f"Put your final integer answer inside \\boxed{{...}}."
                ),
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 1.0,
        "reasoning_effort": effort,
    }
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(API_URL, data=json.dumps(payload).encode(), headers=HEADERS, method="POST")
        with urllib.request.urlopen(req, timeout=300) as r:
            resp = json.loads(r.read())
        dt = time.perf_counter() - t0
        choice = resp["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        passed, pred = grade_aime(item["answer"], content, reasoning)
        usage = resp.get("usage", {})
        cdet = usage.get("completion_tokens_details") or {}
        cjk_ar = len(re.findall(r"[\u0600-\u06FF\u4e00-\u9fff]", reasoning))
        glued = len(re.findall(r"(?<![_/\\\.])[a-z]{18,}(?![_/\\\.])", reasoning))
        return {
            "key": run_key,
            "id": item["id"],
            "set": item["set"],
            "sample": sample_idx,
            "passed": bool(passed),
            "pred": pred,
            "expected": item["answer"],
            "finish_reason": choice.get("finish_reason"),
            "latency_s": round(dt, 3),
            "completion_tokens": usage.get("completion_tokens", 0),
            "accepted_draft": cdet.get("accepted_prediction_tokens", 0),
            "rejected_draft": cdet.get("rejected_prediction_tokens", 0),
            "cjk_ar_chars": cjk_ar,
            "glued_words": glued,
            "error": None,
        }
    except Exception as e:
        return {
            "key": run_key,
            "id": item["id"],
            "set": item["set"],
            "sample": sample_idx,
            "passed": False,
            "pred": None,
            "expected": item["answer"],
            "finish_reason": "error",
            "latency_s": round(time.perf_counter() - t0, 3),
            "completion_tokens": 0,
            "error": str(e),
        }


def run_arm(arm: str, items: list[dict], samples: int, workers: int, effort: str, max_tokens: int):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"aime60_t1_{arm}.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if not r.get("error"):
                        done.add(r["key"])
    tasks = [(it, s) for s in range(samples) for it in items if f"{it['id']}__s{s}" not in done]
    model_name = ARM_MODELS[arm]
    print(f"=== AIME60 temp=1.0 | arm={arm} ({model_name}) | todo={len(tasks)}/{len(items)*samples} | effort={effort} | max_tok={max_tokens} ===", flush=True)
    lock = threading.Lock()
    completed = 0
    passed = 0
    tot_tok = 0
    t0 = time.perf_counter()
    with open(out_path, "a") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_one, it, s, model_name, effort, max_tokens) for it, s in tasks]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                with lock:
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    completed += 1
                    passed += int(rec["passed"])
                    tot_tok += rec["completion_tokens"]
                    el = time.perf_counter() - t0
                    mark = "PASS" if rec["passed"] else "FAIL"
                    print(
                        f"[{completed:3d}/{len(tasks)}] {rec['key']:13s} {mark} "
                        f"| {rec['completion_tokens']:4d}t | {rec['latency_s']:5.1f}s | {rec['finish_reason']:6s} "
                        f"| agg={tot_tok/el:5.1f} t/s | pred={rec['pred']} exp={rec['expected']}",
                        flush=True,
                    )
    print(f"=== Done {arm}: {passed}/{completed} ({100*passed/max(1,completed):.1f}%) in {time.perf_counter()-t0:.1f}s ===", flush=True)


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def analyze(items: list[dict], samples: int, adap_arm: str = "adaptive_a01"):
    def load(arm):
        by_id = {it["id"]: [] for it in items}
        p = os.path.join(RESULTS_DIR, f"aime60_t1_{arm}.jsonl")
        with open(p) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    by_id[r["id"]].append(r)
        return by_id

    base = load("baseline")
    adap = load(adap_arm)

    print(f"\n=== Paired AIME 2024 + 2025 Analysis (baseline vs {adap_arm}, temp=1.0, top_p=1.0) ===")
    for subset in ["AIME2024", "AIME2025", "COMBINED"]:
        sub_ids = [it["id"] for it in items if subset == "COMBINED" or it["set"] == subset]
        b_p1 = [pass_at_k(len(base[i]), sum(r["passed"] for r in base[i]), 1) for i in sub_ids]
        a_p1 = [pass_at_k(len(adap[i]), sum(r["passed"] for r in adap[i]), 1) for i in sub_ids]
        b_pk = [pass_at_k(len(base[i]), sum(r["passed"] for r in base[i]), samples) for i in sub_ids]
        a_pk = [pass_at_k(len(adap[i]), sum(r["passed"] for r in adap[i]), samples) for i in sub_ids]
        diffs = [a - b for a, b in zip(a_p1, b_p1)]
        mean_b1, mean_a1 = 100 * sum(b_p1) / len(sub_ids), 100 * sum(a_p1) / len(sub_ids)
        mean_bk, mean_ak = 100 * sum(b_pk) / len(sub_ids), 100 * sum(a_pk) / len(sub_ids)

        rng = random.Random(12345)
        obs = sum(diffs) / len(diffs)
        ge = 0
        trials = 20000
        for _ in range(trials):
            s = sum((d if rng.random() < 0.5 else -d) for d in diffs) / len(diffs)
            if abs(s) >= abs(obs) - 1e-12:
                ge += 1
        p_perm = (ge + 1) / (trials + 1)

        boots = []
        n = len(diffs)
        for _ in range(10000):
            boots.append(100 * sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
        boots.sort()
        ci_lo, ci_hi = boots[250], boots[9750]

        b_toks = [r["completion_tokens"] for i in sub_ids for r in base[i]]
        a_toks = [r["completion_tokens"] for i in sub_ids for r in adap[i]]
        b_trunc = sum(1 for i in sub_ids for r in base[i] if r["finish_reason"] == "length")
        a_trunc = sum(1 for i in sub_ids for r in adap[i] if r["finish_reason"] == "length")
        a_win_p = sum(1 for d in diffs if d > 1e-9)
        b_win_p = sum(1 for d in diffs if d < -1e-9)
        print(
            f"{subset:8s} (N={len(sub_ids):2d}x{samples}={len(sub_ids)*samples:3d}) | "
            f"pass@1: base={mean_b1:5.2f}% adap={mean_a1:5.2f}% ({mean_a1-mean_b1:+6.2f}%, 95% CI [{ci_lo:+.2f}%, {ci_hi:+.2f}%], p={p_perm:.4f}) | "
            f"pass@{samples}: base={mean_bk:5.2f}% adap={mean_ak:5.2f}% ({mean_ak-mean_bk:+6.2f}%) | "
            f"probs A>B/B>A={a_win_p}/{b_win_p} | avg_tok={sum(b_toks)/len(b_toks):.0f}->{sum(a_toks)/len(a_toks):.0f} | trunc={b_trunc}->{a_trunc}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["baseline", "adaptive_a00", "adaptive_a01", "both", "analyze"], required=True)
    ap.add_argument("--compare", default="adaptive_a01", help="Adaptive arm name for --arm analyze")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=4096)
    args = ap.parse_args()

    items = ensure_dataset()
    if args.arm in ("baseline", "both"):
        run_arm("baseline", items, args.samples, args.workers, args.effort, args.max_tokens)
    if args.arm == "adaptive_a00":
        run_arm("adaptive_a00", items, args.samples, args.workers, args.effort, args.max_tokens)
        analyze(items, args.samples, adap_arm="adaptive_a00")
    if args.arm in ("adaptive_a01", "both"):
        run_arm("adaptive_a01", items, args.samples, args.workers, args.effort, args.max_tokens)
        analyze(items, args.samples, adap_arm="adaptive_a01")
    if args.arm == "analyze":
        analyze(items, args.samples, adap_arm=args.compare)


if __name__ == "__main__":
    main()
