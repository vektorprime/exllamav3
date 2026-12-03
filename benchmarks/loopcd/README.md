# LoopCD Benchmarks on Inkling-2-Mini EXL3

Reproducible AIME 2024 + AIME 2025 evaluation scripts, dataset, raw rollout logs, and bit-exactness verification suite for **LoopCD** ([arXiv:2610.02185](https://arxiv.org/abs/2610.02185)) on `turboderp/Inkling-2-Mini-exl3` (`sc_4.10bpw`).

## AIME 2024 + AIME 2025 Results (`temp=1.0`, `top_p=1.0`, `reasoning_effort="low"`, `max_tokens=4096`, `k=2`)

| Benchmark | Arm | `pass@1` | Δ vs Base (95% CI) | Paired Perm $p$ | `pass@2` | `pass@2` Δ | Probs `A>B / B>A` | Avg Tok | Trunc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **AIME 2024** (`30×2=60`) | Baseline (`off`) | `66.67%` | — | — | `70.00%` | — | — | 2,442 | 19 |
| | Adaptive (`alpha=0.0`) | `78.33%` | `+11.67%` `[+3.33%, +21.67%]` | `0.0316` | `83.33%` | `+13.33%` | `6 / 0` | 2,158 (`-11.6%`) | 12 (`-37%`) |
| | **Adaptive (`alpha=0.1`)** | **`81.67%`** | **`+15.00%`** `[+1.67%, +28.33%]` | `0.0653` | **`90.00%`** | **`+20.00%`** | **`8 / 2`** | **2,071 (`-15.2%`)** | **9 (`-53%`)** |
| **AIME 2025** (`30×2=60`) | Baseline (`off`) | `58.33%` | — | — | `66.67%` | — | — | 2,570 | 23 |
| | Adaptive (`alpha=0.0`) | `60.00%` | `+1.67%` `[-10.00%, +13.33%]` | `1.0000` | `66.67%` | `+0.00%` | `3 / 4` | 2,513 (`-2.2%`) | 21 (`-9%`) |
| | **Adaptive (`alpha=0.1`)** | **`71.67%`** | **`+13.33%`** `[+5.00%, +23.33%]` | **`0.0161`** | **`76.67%`** | **`+10.00%`** | **`7 / 0`** | **2,412 (`-6.1%`)** | **17 (`-26%`)** |
| **COMBINED** (`60×2=120`) | Baseline (`off`) | `62.50%` (`75/120`) | — | — | `68.33%` (`41/60`) | — | — | 2,506 | 42 |
| | Adaptive (`alpha=0.0`) | `69.17%` (`83/120`) | `+6.67%` `[-0.83%, +14.17%]` | `0.1397` | `75.00%` (`45/60`) | `+6.67%` | `9 / 4` | 2,336 (`-6.8%`) | 33 (`-21%`) |
| | **Adaptive (`alpha=0.1`)** | **`76.67%`** (`92/120`) | **`+14.17%`** `[+6.67%, +22.50%]` | **`0.0015`** | **`83.33%`** (`50/60`) | **`+15.00%`** | **`15 / 2`** | **2,242 (`-10.5%`)** | **26 (`-38%`)** |

- **Direct `alpha=0.1` vs `alpha=0.0`:** `+7.50%` `pass@1`, `10 / 3` problem wins (paired perm $p = 0.0632$).
- **Wall time (2× RTX 3080 20GB, `workers=2`):** Baseline `51.5 min` (`97.3 T/s`), Adaptive `alpha=0.0` `57.8 min` (`+12.2%`), **Adaptive `alpha=0.1` `52.0 min` (`+0.9%` — essentially free due to `-10.5%` fewer tokens & recovered MTP draft acceptance)**.
- **Cleanliness:** CJK/Arabic leakage dropped from `7/120` (`alpha=0.0`) to `1/120` (`alpha=0.1`) with `0/120` glued-word rollouts.

## Files

- `aime_60.json` — All 60 official AIME 2024 + AIME 2025 problems and integer answers
- `run_aime_sampled.py` — Multi-sample runner & paired permutation / bootstrap CI analyzer
- `results/aime60_t1_baseline.jsonl` — Raw Baseline (`LoopCD off`) rollouts
- `results/aime60_t1_adaptive_a00.jsonl` — Raw Adaptive (`w=0.8, alpha=0.0`) rollouts
- `results/aime60_t1_adaptive_a01.jsonl` — Raw Adaptive (`w=0.8, alpha=0.1`) rollouts
- `test_loopcd.py` — Bit-exactness & zero-leakage gate (`off == hidden(w=0) == logits(w=0)` over 360 tokens with MTP active)

## Reproducing

```bash
# Re-analyze the saved results (no server needed)
python3 benchmarks/loopcd/run_aime_sampled.py --arm analyze --compare adaptive_a01

# Run against any OpenAI-compatible server (e.g. TabbyAPI / LiteLLM)
export OPENAI_BASE_URL=http://localhost:5000/v1/chat/completions
export BASELINE_MODEL=Inkling-2-Mini
export ADAPTIVE_MODEL=Inkling-2-Mini-LoopCD-Logits
python3 benchmarks/loopcd/run_aime_sampled.py --arm both --samples 2 --workers 2 --effort low --max-tokens 4096
```
