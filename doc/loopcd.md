# LoopCD: Loop-wise Contrastive Decoding in ExLlamaV3

Native training-free implementation of **LoopCD** ([arXiv:2610.02185](https://arxiv.org/abs/2610.02185), *"Decoding Looped Transformers Better for (Almost) Free"*) in ExLlamaV3 for looped Transformer architectures such as **Inkling-2-Mini** (`Inkling2LoopForConditionalGeneration`).

## Overview

Looped Transformers execute a shared middle block across $R$ recurrent passes (e.g., Inkling-2-Mini runs layers `6..17` for $R=3$ passes between a 6-layer prelude and 6-layer coda). LoopCD contrasts the final recurrent state $h_R$ against an earlier pass $h_b$ (default $b=1$) with zero retraining:

- **LoopCD-Logits (`mode="logits"`, Eq. 3 & 4, recommended):**
  Evaluates the coda + `lm_head` on both $h_b$ and $h_R$ with full recurrent/coda state isolation (`ConvTailBank` + SWA shift guard + MTP `export_states` isolation), then combines them in FP32:
  - **Adaptive margin gating (Eq. 4, `adaptive=True`):**
    $$\omega_t = \omega_{\max}\bigl(1 - (p_{R,(1)} - p_{R,(2)})\bigr)$$
  - **Adaptive plausibility constraint (`alpha=0.1` default, Contrastive Decoding — Li et al., 2022):**
    Computes shift-invariant log-probability contrast $\Delta = \log p_R - \log p_b$ (Appendix A.3) and restricts positive contrastive boosting to plausible candidates $\mathcal{V}_{\text{head}} = \{v : p_R(v) \ge \alpha \cdot p_{R,(1)}\}$:
    $$\Delta'_v = \begin{cases} \Delta_v & \text{if } p_R(v) \ge \alpha \cdot p_{R,(1)} \\ \min(\Delta_v, 0) & \text{otherwise} \end{cases}, \qquad z' = z_R + \omega_t \Delta'$$
    On looped models not trained with early-exit supervision on pass 1 (like Inkling-2-Mini), unconstrained `alpha=0.0` can vault `<0.1%` foreign synonyms or no-space BPE tokens into the top-k. Adding `alpha=0.1` completely eliminates this failure mode, doubles MTP draft acceptance on long contexts, and significantly improves AIME accuracy.
- **LoopCD-Hidden (`mode="hidden"`, Eq. 2):**
  $$h' = h_R + \omega (h_R - h_b)$$
  Applied to the active Block Attention Residual stack slots immediately before the coda (`layers 18..23`). Runs the coda and `lm_head` only once (zero extra output compute).
- **Optional modes:**
  - `orthogonal=True` (Sec. 5.2 / App. F.2): projects out the component of $\Delta$ parallel to mean-centered $z_R$.
  - `active_passes` (Sec. 4.3): reduced recurrent depth (e.g., 2 of 3 passes) with automatic MTP tap remapping.
  - **Per-job & concurrent mixed-batch support:** pass `loopcd=LoopCDConfig(...)` to `Job(...)` to run different LoopCD configs (`off`, `hidden`, `logits`) side-by-side inside the same GPU batch.

## Quickstart

### 1. Environment Variables (Works with Unmodified TabbyAPI or Any ExLlamaV3 App)

```bash
# Recommended: Adaptive LoopCD-Logits with plausibility mask (alpha=0.1)
export EXL3_LOOPCD_MODE=logits
export EXL3_LOOPCD_OMEGA=0.8
export EXL3_LOOPCD_ADAPTIVE=1
export EXL3_LOOPCD_ALPHA=0.1
export EXL3_LOOPCD_REF_PASS=1
```

All supported environment variables:

| Variable | Values | Default | Description |
|---|---|---|---|
| `EXL3_LOOPCD_MODE` | `off` \| `hidden` \| `logits` | `off` | Contrastive guidance space |
| `EXL3_LOOPCD_OMEGA` | float in `[-2.0, 10.0]` | `0.0` | Fixed $\omega$ (or $\omega_{\max}$ when `adaptive=1`) |
| `EXL3_LOOPCD_ADAPTIVE` | `0` \| `1` | `0` | Eq. (4) top-2 probability margin gating (`logits` mode) |
| `EXL3_LOOPCD_ALPHA` | float in `[0.0, 1.0]` | `0.1` | Adaptive plausibility cutoff (`0` disables) |
| `EXL3_LOOPCD_REF_PASS` | int $\ge 1$ | `1` | 1-indexed reference loop pass $b$ |
| `EXL3_LOOPCD_PASSES` | int $\ge 1$ or empty | empty | Reduced recurrent depth (`active_passes < loop_passes`) |
| `EXL3_LOOPCD_ORTHOGONAL` | `0` \| `1` | `0` | Orthogonal-only logit re-ranking (Sec. 5.2) |
| `EXL3_LOOPCD_STATS` | `0` \| `1` | `0` | Collect top-1 flip rate / mean $\omega$ / margin telemetry |

### 2. Python API

```python
from exllamav3.util import loopcd
from exllamav3.generator import Job

# Global live configuration (no model reload needed)
loopcd.configure(mode="logits", omega=0.8, adaptive=True, alpha=0.1, ref_pass=1)

# Or per-job override (can mix baseline & LoopCD jobs in the same concurrent batch)
job = Job(
    input_ids=ids,
    max_new_tokens=2048,
    loopcd=loopcd.LoopCDConfig(mode="logits", omega=0.8, adaptive=True, alpha=0.1),
)

# Inspect telemetry & model loop layout
print(loopcd.model_loop_info(model))
print(loopcd.get_stats())
```

## Benchmarks (`turboderp/Inkling-2-Mini-exl3` @ `sc_4.10bpw`, 2× RTX 3080 20GB)

### AIME 2024 + AIME 2025 (Native Sampling: `temp=1.0`, `top_p=1.0`, `effort="low"`, `k=2`, 120 rollouts/arm)

| Benchmark | Arm | `pass@1` | Δ vs Base (95% CI) | Paired Perm $p$ | `pass@2` | Probs `A>B / B>A` | Avg Tok | Trunc | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **AIME 2024** (`30×2`) | Baseline (`off`) | `66.67%` | — | — | `70.00%` | — | 2,442 | 19 | — |
| | Adaptive (`alpha=0.0`) | `78.33%` | `+11.67%` `[+3.3%, +21.7%]` | `0.0316` | `83.33%` | `6 / 0` | 2,158 | 12 | — |
| | **Adaptive (`alpha=0.1`)** | **`81.67%`** | **`+15.00%`** `[+1.7%, +28.3%]` | `0.0653` | **`90.00%`** | **`8 / 2`** | **2,071** | **9** | — |
| **AIME 2025** (`30×2`) | Baseline (`off`) | `58.33%` | — | — | `66.67%` | — | 2,570 | 23 | — |
| | Adaptive (`alpha=0.0`) | `60.00%` | `+1.67%` `[-10.0%, +13.3%]` | `1.0000` | `66.67%` | `3 / 4` | 2,513 | 21 | — |
| | **Adaptive (`alpha=0.1`)** | **`71.67%`** | **`+13.33%`** `[+5.0%, +23.3%]` | **`0.0161`** | **`76.67%`** | **`7 / 0`** | **2,412** | **17** | — |
| **COMBINED** (`60×2`) | Baseline (`off`) | `62.50%` | — | — | `68.33%` | — | 2,506 | 42 | `51.5 min` |
| | Adaptive (`alpha=0.0`) | `69.17%` | `+6.67%` `[-0.8%, +14.2%]` | `0.1397` | `75.00%` | `9 / 4` | 2,336 | 33 | `57.8 min` (`+12.2%`) |
| | **Adaptive (`alpha=0.1`)** | **`76.67%`** | **`+14.17%`** `[+6.7%, +22.5%]` | **`0.0015`** | **`83.33%`** | **`15 / 2`** | **2,242** | **26** | **`52.0 min` (`+0.9%`)** |

### BFCL v3 Live Tool Calling (`temp=1.0`, `top_p=1.0`, `effort="medium"`, `30×2 = 60` rollouts/arm)

| Arm | `pass@1` | `pass@2` | `live_multiple` `pass@1` | Probs `A>B / B>A` | Avg Tok | MTP Acc | Wall Time | Garble (`CJK/glued`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`off`) | `60.00%` (`36/60`) | `73.33%` | `45.0%` | — | 210.3 | `32.5%` | `156.5 s` | `1 / 0` |
| **Adaptive (`w=0.8, alpha=0.1`)** | **`65.00%`** (`39/60`) | `70.00%` | **`60.0%`** (`+15%`) | **`4 / 1`** | **192.5** (`-8.5%`) | **`32.4%`** | **`160.9 s` (`+2.8%`)** | **`0 / 0`** |

See [`benchmarks/loopcd/`](../benchmarks/loopcd/) for the AIME dataset, evaluation scripts, verification suite, and raw JSONL rollout logs.

## Implementation Files

- `exllamav3/util/loopcd.py` — core LoopCD engine (`LoopCDConfig`, hidden/logits contrast, adaptive margin gating, plausibility mask, orthogonal projection, coda state snapshot/restore, mixed-batch forward, telemetry)
- `exllamav3/model/model_ls.py` — `forward_ls` LoopCD dispatch & `run_section` reduced-depth prefill support
- `exllamav3/generator/job.py` — per-job `loopcd` config & requeue persistence
- `exllamav3/generator/generator.py` — reduced-depth MTP draft guard & per-row `loopcd_rows` batch wiring
