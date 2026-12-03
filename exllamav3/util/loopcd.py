from __future__ import annotations
import os
import threading
from dataclasses import dataclass
import torch
from ..modules.hyperconnections import hc_flush

"""
LoopCD: Loop-wise Contrastive Decoding for Looped Transformers (arXiv:2610.02185,
"Decoding Looped Transformers Better for (Almost) Free").

Contrasts the final recurrent state h_R against an earlier recurrent iteration h_b
(default b = 1, i.e. first completed loop pass) in one of two spaces:

  - LoopCD-Hidden (mode="hidden", Eq. 2):
        h' = h_R + omega * (h_R - h_b)
    Applied right before the coda layers (for Inkling-2-Mini, layers 18..23 + attn_res.output +
    norm + unembed). Executes the coda and lm_head once (zero extra output overhead).

  - LoopCD-Logits (mode="logits", Eq. 3):
        z_b = lm_head(coda(h_b)),   z_R = lm_head(coda(h_R))
        z'  = z_R + omega * (z_R - z_b)
    Snapshots and restores coda recurrent states (conv tails and, when shifting or prefilling,
    sliding-window KV rings) around the reference coda pass so z_R writes the exact unguided KV
    and recurrent states with zero leakage.

  - Adaptive strength (adaptive=True, Eq. 4, for mode="logits"):
        p_R = softmax(z_R)
        omega_t = omega * (1 - (p_{R,(1)} - p_{R,(2)}))
    Scales guidance per token by uncertainty (top-2 probability margin), applying full omega on
    contested tokens and withholding updates on confident decisions.

  - Optional orthogonal-only re-ranking (orthogonal=True, Section 5.2 / Appendix F.2):
    Projects out the component of (z_R - z_b) parallel to mean-centered z_R, isolating pure token
    re-ranking without temperature sharpening.

  - Optional reduced recurrent depth (active_passes < loop_passes, Section 4.3):
    Runs fewer recurrent passes (e.g. 2 of 3 on Inkling-2-Mini) and uses LoopCD to recover
    accuracy at lower forward compute.

Environment defaults (read at import; can be changed live via configure() / POST /v1/loopcd):
    EXL3_LOOPCD_MODE        off | hidden | logits   (default: off)
    EXL3_LOOPCD_OMEGA       float >= 0              (default: 0.0)
    EXL3_LOOPCD_ADAPTIVE    0 | 1                   (default: 0)
    EXL3_LOOPCD_ALPHA       float in [0, 1]         (default: 0.1; Contrastive Decoding plausibility cutoff)
    EXL3_LOOPCD_REF_PASS    int >= 1                (default: 1, i.e. h_1)
    EXL3_LOOPCD_PASSES      int >= 1 or empty       (default: empty = full loop_passes)
    EXL3_LOOPCD_ORTHOGONAL  0 | 1                   (default: 0)
    EXL3_LOOPCD_STATS       0 | 1                   (default: 0)
"""


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    try:
        return float(v)
    except ValueError:
        return default


def _env_int(name: str, default: int | None) -> int | None:
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    try:
        return int(v)
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in ("", "0", "false", "off", "no")


@dataclass(frozen=True)
class LoopCDConfig:
    mode: str = "off"                 # "off" | "hidden" | "logits"
    omega: float = 0.0                # Fixed omega (or omega_max when adaptive=True)
    adaptive: bool = False            # Eq. (4) top-2 margin gating (logits mode)
    alpha: float = 0.1                # Adaptive plausibility cutoff: p_R(v) >= alpha * p_{R,(1)} (0 disables)
    ref_pass: int = 1                 # 1-indexed reference iteration b (paper default: 1 = h_1)
    active_passes: int | None = None  # Reduced recurrent depth (None = full loop_passes)
    orthogonal: bool = False          # Section 5.2 orthogonal-only logit re-ranking
    collect_stats: bool = False       # Record flip-rate / margin / omega stats (syncs per step)

    def validate(self) -> LoopCDConfig:
        mode = (self.mode or "off").strip().lower()
        if mode not in ("off", "hidden", "logits"):
            raise ValueError(f"LoopCD mode must be 'off', 'hidden', or 'logits', got {self.mode!r}")
        omega = float(self.omega)
        if omega < -2.0 or omega > 10.0:
            raise ValueError(f"LoopCD omega out of safe range [-2.0, 10.0]: {omega}")
        alpha = float(self.alpha)
        if alpha < 0.0 or alpha > 1.0:
            raise ValueError(f"LoopCD alpha out of safe range [0.0, 1.0]: {alpha}")
        ref_pass = int(self.ref_pass)
        if ref_pass < 1:
            raise ValueError(f"LoopCD ref_pass must be >= 1, got {ref_pass}")
        ap = None if self.active_passes is None else int(self.active_passes)
        if ap is not None and ap < 1:
            raise ValueError(f"LoopCD active_passes must be >= 1, got {ap}")
        return LoopCDConfig(
            mode=mode,
            omega=omega,
            adaptive=bool(self.adaptive),
            alpha=alpha,
            ref_pass=ref_pass,
            active_passes=ap,
            orthogonal=bool(self.orthogonal),
            collect_stats=bool(self.collect_stats),
        )

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "omega": self.omega,
            "adaptive": self.adaptive,
            "alpha": self.alpha,
            "ref_pass": self.ref_pass,
            "active_passes": self.active_passes,
            "orthogonal": self.orthogonal,
            "collect_stats": self.collect_stats,
        }


class _Telemetry:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.steps = 0
            self.tokens = 0
            self.top1_flips = 0
            self.omega_sum = 0.0
            self.margin_sum = 0.0
            self.delta_l2_sum = 0.0

    def record_hidden(self, n_tokens: int, omega: float, delta_l2: float | None = None):
        with self.lock:
            self.steps += 1
            self.tokens += n_tokens
            self.omega_sum += omega * n_tokens
            if delta_l2 is not None:
                self.delta_l2_sum += delta_l2 * n_tokens

    def record_logits(
        self,
        n_tokens: int,
        flips: int | None = None,
        omega_sum: float | None = None,
        margin_sum: float | None = None,
    ):
        with self.lock:
            self.steps += 1
            self.tokens += n_tokens
            if flips is not None:
                self.top1_flips += flips
            if omega_sum is not None:
                self.omega_sum += omega_sum
            if margin_sum is not None:
                self.margin_sum += margin_sum

    def snapshot(self) -> dict:
        with self.lock:
            tok = self.tokens
            return {
                "steps": self.steps,
                "tokens": tok,
                "top1_flips": self.top1_flips,
                "flip_rate": (self.top1_flips / tok) if tok > 0 else 0.0,
                "mean_omega": (self.omega_sum / tok) if tok > 0 else 0.0,
                "mean_margin": (self.margin_sum / tok) if tok > 0 else 0.0,
                "mean_delta_l2": (self.delta_l2_sum / tok) if tok > 0 else 0.0,
            }


_cfg_lock = threading.Lock()
_global_cfg: LoopCDConfig = LoopCDConfig(
    mode=os.environ.get("EXL3_LOOPCD_MODE", "off").strip().lower() or "off",
    omega=_env_float("EXL3_LOOPCD_OMEGA", 0.0),
    adaptive=_env_bool("EXL3_LOOPCD_ADAPTIVE", False),
    alpha=_env_float("EXL3_LOOPCD_ALPHA", 0.1),
    ref_pass=_env_int("EXL3_LOOPCD_REF_PASS", 1) or 1,
    active_passes=_env_int("EXL3_LOOPCD_PASSES", None),
    orthogonal=_env_bool("EXL3_LOOPCD_ORTHOGONAL", False),
    collect_stats=_env_bool("EXL3_LOOPCD_STATS", False),
).validate()
_telemetry = _Telemetry()


def get_config() -> LoopCDConfig:
    return _global_cfg


def configure(**kwargs) -> LoopCDConfig:
    global _global_cfg
    reset_stats = kwargs.pop("reset_stats", False)
    with _cfg_lock:
        cur = _global_cfg.to_dict()
        for k, v in kwargs.items():
            if k not in cur:
                raise ValueError(f"Unknown LoopCD parameter: {k!r}")
            cur[k] = v
        new_cfg = LoopCDConfig(**cur).validate()
        _global_cfg = new_cfg
    if reset_stats:
        _telemetry.reset()
    return new_cfg


def reset_stats():
    _telemetry.reset()


def get_stats() -> dict:
    return _telemetry.snapshot()


def parse_model_tag(model_name: str | None) -> LoopCDConfig | None:
    """
    Parse optional per-request LoopCD preset from a model ID suffix (e.g. routed from LiteLLM):
      ...#off  / ...#loopcd-off                  -> mode="off", omega=0.0
      ...#loopcd-logits                          -> mode="logits", omega=0.8, adaptive=True, ref_pass=1
      ...#loopcd-hidden                          -> mode="hidden", omega=0.3, adaptive=False, ref_pass=1
      ...#loopcd-logits:<omega>[:fixed|adaptive] -> custom logits strength
      ...#loopcd-hidden:<omega>                  -> custom hidden strength
    Returns None if no recognized #tag is present (falls back to global /v1/loopcd state).
    """
    if not model_name or "#" not in model_name:
        return None
    tag = model_name.rsplit("#", 1)[1].strip().lower()
    if tag in ("off", "baseline", "loopcd-off"):
        return LoopCDConfig(mode="off", omega=0.0).validate()
    if tag == "loopcd-logits":
        return LoopCDConfig(mode="logits", omega=0.8, adaptive=True, alpha=0.1, ref_pass=1).validate()
    if tag == "loopcd-hidden":
        return LoopCDConfig(mode="hidden", omega=0.3, adaptive=False, ref_pass=1).validate()
    if tag.startswith("loopcd-logits:"):
        parts = tag.split(":")
        omega = float(parts[1])
        adaptive = True if len(parts) < 3 else (parts[2] != "fixed")
        alpha = float(parts[3]) if len(parts) >= 4 else 0.1
        return LoopCDConfig(mode="logits", omega=omega, adaptive=adaptive, alpha=alpha, ref_pass=1).validate()
    if tag.startswith("loopcd-hidden:"):
        parts = tag.split(":")
        omega = float(parts[1])
        return LoopCDConfig(mode="hidden", omega=omega, adaptive=False, ref_pass=1).validate()
    return None


def parse_request_config(loopcd_dict: dict | None, model_name: str | None) -> LoopCDConfig | None:
    """Resolve per-request LoopCD config from explicit request dict or model #tag; None = use global."""
    if isinstance(loopcd_dict, LoopCDConfig):
        return loopcd_dict
    if isinstance(loopcd_dict, dict) and loopcd_dict:
        base = LoopCDConfig().to_dict()
        for k, v in loopcd_dict.items():
            if k in base and v is not None:
                base[k] = v
        return LoopCDConfig(**base).validate()
    return parse_model_tag(model_name)


def model_loop_info(model) -> dict:
    """Inspect whether a loaded Model supports LoopCD and return its loop layout."""
    if model is None or getattr(model, "component", "text") != "text":
        return {"supported": False}
    c = getattr(model, "config", None)
    if c is None:
        return {"supported": False}
    loop_passes = getattr(c, "loop_passes", 1) or 1
    loop_start = getattr(c, "loop_start", 0) or 0
    loop_end = getattr(c, "loop_end", 0) or 0
    if loop_passes <= 1 or loop_end <= loop_start:
        return {"supported": False}
    num_layers = getattr(c, "num_hidden_layers", loop_end)
    return {
        "supported": True,
        "architecture": getattr(c, "architecture", type(model).__name__),
        "loop_start": loop_start,
        "loop_end": loop_end,
        "loop_passes": loop_passes,
        "prelude_layers": loop_start,
        "loop_layers": loop_end - loop_start,
        "coda_layers": num_layers - loop_end,
    }


def _get_layout(model) -> dict | None:
    """Cached fwd_modules boundary indices for a looped model."""
    layout = getattr(model, "_loopcd_layout", None)
    if layout is not None:
        return layout
    info = model_loop_info(model)
    if not info["supported"]:
        model._loopcd_layout = False
        return None
    loop_start = info["loop_start"]
    loop_end = info["loop_end"]
    loop_passes = info["loop_passes"]
    pass_end = {}
    for fwd_i, (m, inst, _) in enumerate(model.fwd_modules):
        if m.layer_idx == loop_end - 1:
            pass_end[inst] = fwd_i
    if len(pass_end) != loop_passes:
        model._loopcd_layout = False
        return None
    coda_start = pass_end[loop_passes - 1] + 1
    coda_layers = []
    for m, inst, _ in model.fwd_modules[coda_start:]:
        if m.layer_idx is not None:
            coda_layers.append((m, m.layer_idx, inst))
    c = model.config
    bs = getattr(c, "layers_per_block", 0) or 0
    # For Block Attention Residuals (Inkling-2), slots [0 .. 1 + loop_end // bs) hold
    # the running state (slot 0) and block states valid at the end of the loop (blocks 0..2).
    # Slots 1 and 2 are prelude-fixed (diff == 0), while slot 0 and slot 3 carry loop state.
    active_slots = (1 + loop_end // bs) if bs > 0 else None
    layout = {
        "loop_start": loop_start,
        "loop_end": loop_end,
        "loop_passes": loop_passes,
        "pass_end": pass_end,
        "coda_start": coda_start,
        "coda_layers": coda_layers,
        "active_slots": active_slots,
    }
    model._loopcd_layout = layout
    return layout


def resolve_config(model, params: dict | None = None):
    """
    Return (cfg_or_rows, layout) if LoopCD or reduced depth is active for this forward, else (None, None).
    cfg_or_rows is a single LoopCDConfig when uniform across the batch, or list[LoopCDConfig] when mixed.
    """
    rows = params.get("loopcd_rows") if params is not None else None
    if rows is not None:
        resolved = [r if r is not None else _global_cfg for r in rows]
        unique = set(resolved)
        if len(unique) == 1:
            cfg = resolved[0]
            if cfg.mode == "off" and cfg.active_passes is None:
                return None, None
            layout = _get_layout(model)
            if not layout:
                return None, None
            ap = cfg.active_passes
            if cfg.mode == "off" and not (ap is not None and ap < layout["loop_passes"]):
                return None, None
            return cfg, layout
        # Mixed per-row configs in one concurrent batch
        if all(c.mode == "off" and c.active_passes is None for c in resolved):
            return None, None
        layout = _get_layout(model)
        if not layout:
            return None, None
        return resolved, layout

    cfg = params.get("loopcd") if params is not None else None
    if cfg is None:
        cfg = _global_cfg
    if cfg.mode == "off" and cfg.active_passes is None:
        return None, None
    layout = _get_layout(model)
    if not layout:
        return None, None
    total_passes = layout["loop_passes"]
    ap = cfg.active_passes
    reduced = ap is not None and ap < total_passes
    if cfg.mode == "off" and not reduced:
        return None, None
    return cfg, layout


def is_reduced_depth(model, params: dict | None = None) -> bool:
    """True when active_passes < model's full loop_passes."""
    cfg = params.get("loopcd") if params is not None else None
    if cfg is None:
        cfg = _global_cfg
    if cfg.active_passes is None:
        return False
    layout = _get_layout(model)
    if not layout:
        return False
    return cfg.active_passes < layout["loop_passes"]


def reduced_pass_limit(model, params: dict | None = None) -> int | None:
    """Return active_passes if reduced depth is active on this model, else None."""
    cfg = params.get("loopcd") if params is not None else None
    if cfg is None:
        cfg = _global_cfg
    if cfg.active_passes is None:
        return None
    layout = _get_layout(model)
    if not layout:
        return None
    if cfg.active_passes < layout["loop_passes"]:
        return max(1, cfg.active_passes)
    return None


def _snapshot_coda_state(layout: dict, params: dict, seqlen: int):
    """
    Snapshot coda recurrent states before running the reference pass coda(h_b) in LoopCD-Logits.
    - Always saves ConvTailBank rows for active batch slots (tiny, ~150 KB total across layers 18..23).
    - Saves SWA k_state/v_state rows ONLY when seqlen > 16 or a window shift (cache_pos + seqlen > S)
      would occur, preventing double-shifts while keeping 99.6% of decode steps zero-copy on KV rings.
    - Always saves rs.wshift for each active recurrent state.
    """
    rsg = params.get("recurrent_states")
    if not rsg:
        return None
    cache = rsg[0].cache
    all_rec = cache.get_all_recurrent_layers()
    slots = [rs.slot for rs in rsg]
    saved_tails = []
    saved_swa = []
    saved_wshifts = [getattr(rs, "wshift", 0) for rs in rsg]
    for m, layer_idx, inst in layout["coda_layers"]:
        rsl = all_rec.get((layer_idx, inst))
        if rsl is None:
            continue
        if getattr(rsl, "tails", None) is not None and rsl.tails.buf.device.type != "meta":
            saved_tails.append((rsl.tails.buf, [(s, rsl.tails.buf[s].clone()) for s in slots]))
        if hasattr(rsl, "k_state") and rsl.k_state.device.type != "meta":
            attn = getattr(m, "attn", None)
            kv_size = getattr(attn, "kv_state_size", 0) if attn is not None else 0
            need_slots = []
            for rs in rsg:
                cache_pos = rs.position - rs.window_beg
                if seqlen > 16 or (kv_size > 0 and cache_pos + seqlen > kv_size):
                    need_slots.append(rs.slot)
            if need_slots:
                saved_swa.append((
                    rsl.k_state,
                    rsl.v_state,
                    [(s, rsl.k_state[s].clone(), rsl.v_state[s].clone()) for s in need_slots],
                ))
    return (rsg, saved_tails, saved_swa, saved_wshifts)


def _restore_coda_state(snap):
    if snap is None:
        return
    rsg, saved_tails, saved_swa, saved_wshifts = snap
    for buf, entries in saved_tails:
        for s, t in entries:
            buf[s].copy_(t)
    for k_state, v_state, entries in saved_swa:
        for s, ks, vs in entries:
            k_state[s].copy_(ks)
            v_state[s].copy_(vs)
    for rs, ws in zip(rsg, saved_wshifts):
        if hasattr(rs, "wshift"):
            rs.wshift = ws


def _combine_hidden(h_R: torch.Tensor, h_b: torch.Tensor, cfg: LoopCDConfig, active_slots: int | None) -> torch.Tensor:
    """Eq. (2): h' = h_R + omega * (h_R - h_b)."""
    if cfg.omega == 0.0:
        if cfg.collect_stats:
            _telemetry.record_hidden(h_R.shape[0] * h_R.shape[1], 0.0, 0.0)
        return h_R
    out = h_R.clone()
    if out.dim() == 4 and active_slots is not None:
        diff = out[:, :, :active_slots] - h_b
        out[:, :, :active_slots].add_(diff, alpha=cfg.omega)
    else:
        diff = out - h_b
        out.add_(diff, alpha=cfg.omega)
    if cfg.collect_stats:
        delta_l2 = float(diff.float().norm(dim=-1).mean().item())
        _telemetry.record_hidden(out.shape[0] * out.shape[1], cfg.omega, delta_l2)
    else:
        _telemetry.record_hidden(out.shape[0] * out.shape[1], cfg.omega)
    return out


def _combine_logits(z_R: torch.Tensor, z_b: torch.Tensor, cfg: LoopCDConfig) -> torch.Tensor:
    """Eq. (3) fixed or Eq. (4) adaptive contrastive logit guidance, with optional plausibility mask & orthogonal projection."""
    n_tokens = z_R.shape[0] * z_R.shape[1]
    if cfg.omega == 0.0:
        if cfg.collect_stats:
            _telemetry.record_logits(n_tokens, flips=0, omega_sum=0.0, margin_sum=0.0)
        else:
            _telemetry.record_logits(n_tokens)
        return z_R

    z_r_f = z_R.float()
    z_b_f = z_b.float()

    # Use shift-invariant log-probability contrast (Appendix A.3) when plausibility masking is active
    # so any arbitrary logit offset between pass b and pass R cannot distort the masked tail.
    probs = None
    top2 = None
    if cfg.alpha > 0.0:
        log_p_r = torch.log_softmax(z_r_f, dim=-1)
        log_p_b = torch.log_softmax(z_b_f, dim=-1)
        delta = log_p_r - log_p_b
        probs = log_p_r.exp()
        top2 = torch.topk(probs, 2, dim=-1).values
    else:
        delta = z_r_f - z_b_f

    if cfg.orthogonal:
        z_c = z_r_f - z_r_f.mean(dim=-1, keepdim=True)
        d_c = delta - delta.mean(dim=-1, keepdim=True)
        denom = z_c.square().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        proj = (d_c * z_c).sum(dim=-1, keepdim=True) / denom
        delta = d_c - proj * z_c

    if cfg.alpha > 0.0:
        # Adaptive plausibility constraint (Contrastive Decoding, Li et al. 2022):
        # Only tokens with p_R(v) >= alpha * p_{R,(1)} can receive positive contrastive boosting.
        # Implausible tail tokens (e.g. <0.1% foreign synonyms or no-space BPE variants) can never
        # be vaulted into the top-k by large negative reference logits z_b.
        plausible = probs >= (cfg.alpha * top2[..., 0:1])
        delta = torch.where(plausible, delta, delta.clamp_max(0.0))

    if cfg.adaptive:
        if top2 is None:
            probs = torch.softmax(z_r_f, dim=-1)
            top2 = torch.topk(probs, 2, dim=-1).values
        margin = top2[..., 0:1] - top2[..., 1:2]       # p_{R,(1)} - p_{R,(2)}
        omega_eff = cfg.omega * (1.0 - margin)          # Eq. (4)
        z_out = z_r_f + omega_eff * delta
    else:
        margin = None
        omega_eff = None
        z_out = z_r_f + cfg.omega * delta

    if cfg.collect_stats:
        top_r = torch.argmax(z_r_f, dim=-1)
        top_g = torch.argmax(z_out, dim=-1)
        flips = int((top_r != top_g).sum().item())
        if omega_eff is not None:
            o_sum = float(omega_eff.sum().item())
            m_sum = float(margin.sum().item())
        else:
            o_sum = cfg.omega * n_tokens
            if top2 is None:
                probs_s = torch.softmax(z_r_f, dim=-1)
                top2 = torch.topk(probs_s, 2, dim=-1).values
            m_sum = float((top2[..., 0] - top2[..., 1]).sum().item())
        _telemetry.record_logits(n_tokens, flips=flips, omega_sum=o_sum, margin_sum=m_sum)
    else:
        _telemetry.record_logits(n_tokens, omega_sum=(None if cfg.adaptive else cfg.omega * n_tokens))

    return z_out.to(z_R.dtype)


def forward_loopcd(model, x: torch.Tensor, params: dict, cfg, layout: dict) -> torch.Tensor:
    """
    Execute Model.forward_ls with LoopCD (hidden or logits) and/or reduced recurrent depth.
    Supports both a single LoopCDConfig (uniform batch) and list[LoopCDConfig] (mixed per-row batch).
    """
    if isinstance(cfg, list):
        return _forward_loopcd_mixed(model, x, params, cfg, layout)

    total_passes = layout["loop_passes"]
    active_passes = cfg.active_passes if cfg.active_passes is not None else total_passes
    active_passes = max(1, min(active_passes, total_passes))
    pass_end = layout["pass_end"]
    coda_start = layout["coda_start"]
    active_slots = layout["active_slots"]
    loop_start = layout["loop_start"]
    loop_end = layout["loop_end"]

    # If reduced depth skips a pass carrying an MTP export tap, remap it to the last active pass
    orig_exports = None
    if active_passes < total_passes and params.get("export_state_layers"):
        orig_exports = params["export_state_layers"]
        remapped = {
            (e[0], min(e[1], active_passes - 1)) if isinstance(e, tuple) and loop_start <= e[0] < loop_end and e[1] >= active_passes else e
            for e in orig_exports
        }
        if remapped != orig_exports:
            params["export_state_layers"] = remapped
        else:
            orig_exports = None

    try:
        return _forward_loopcd_inner(model, x, params, cfg, layout, active_passes, pass_end, coda_start, active_slots)
    finally:
        if orig_exports is not None:
            params["export_state_layers"] = orig_exports


def _forward_loopcd_inner(model, x: torch.Tensor, params: dict, cfg: LoopCDConfig, layout: dict, active_passes: int, pass_end: dict, coda_start: int, active_slots: int | None) -> torch.Tensor:
    # Mode "off" or single-pass reduced depth: no contrastive pair, just run up to active_passes + coda
    if cfg.mode == "off" or active_passes < 2:
        x = model.run_section(x, params, 0, pass_end[active_passes - 1] + 1, False)
        x = model.run_section(x, params, coda_start, len(model.fwd_modules), False)
        return x

    ref_pass = max(1, min(cfg.ref_pass, active_passes - 1))
    ref_end = pass_end[ref_pass - 1] + 1
    final_end = pass_end[active_passes - 1] + 1

    # Phase 1: Prelude + loop passes 1 .. ref_pass -> h_b
    x = model.run_section(x, params, 0, ref_end, False)
    if cfg.mode == "hidden":
        h_b = x[:, :, :active_slots].clone() if (x.dim() == 4 and active_slots is not None) else x.clone()
    else:
        h_b = x.clone()

    # Phase 2: Remaining loop passes (ref_pass + 1) .. active_passes -> h_R
    x = model.run_section(x, params, ref_end, final_end, False)

    # Phase 3: Contrastive guidance + coda + lm_head
    if cfg.mode == "hidden":
        x_guided = _combine_hidden(x, h_b, cfg, active_slots)
        return model.run_section(x_guided, params, coda_start, len(model.fwd_modules), False)

    # mode == "logits": run reference pass coda(h_b) with isolated coda state, restore, then run coda(h_R)
    ref_params = {
        k: v for k, v in params.items()
        if k not in ("export_state_layers", "export_state_norm_keys", "export_states", "resid_pending", "hc_pending")
    }
    snap = _snapshot_coda_state(layout, params, seqlen=h_b.shape[1])
    z_b = model.run_section(h_b, ref_params, coda_start, len(model.fwd_modules), False)
    hc_flush(ref_params)
    ref_params.pop("resid_defer", None)
    ref_pending = ref_params.pop("resid_pending", None)
    if ref_pending is not None:
        z_b = z_b + ref_pending
    _restore_coda_state(snap)

    z_R = model.run_section(x, params, coda_start, len(model.fwd_modules), False)
    hc_flush(params)
    params.pop("resid_defer", None)
    pending = params.pop("resid_pending", None)
    if pending is not None:
        z_R = z_R + pending

    return _combine_logits(z_R, z_b, cfg)


def _forward_loopcd_mixed(model, x: torch.Tensor, params: dict, row_cfgs: list[LoopCDConfig], layout: dict) -> torch.Tensor:
    """
    Concurrent mixed-batch LoopCD: each batch row r uses its own LoopCDConfig (off / hidden / logits)
    in a single shared forward pass. Useful for side-by-side comparison across LiteLLM variants.
    """
    total_passes = layout["loop_passes"]
    pass_end = layout["pass_end"]
    coda_start = layout["coda_start"]
    active_slots = layout["active_slots"]

    # Determine earliest reference pass needed across active rows (default 1)
    active_rows = [c for c in row_cfgs if c.mode != "off"]
    need_logits = any(c.mode == "logits" for c in active_rows)
    need_hidden = any(c.mode == "hidden" and c.omega != 0.0 for c in active_rows)
    ref_passes = sorted({max(1, min(c.ref_pass, total_passes - 1)) for c in active_rows})

    # Run prelude + all loop passes, capturing h_b snapshots at each requested ref_pass
    snapshots: dict[int, torch.Tensor] = {}
    cur = 0
    for rp in ref_passes:
        end_i = pass_end[rp - 1] + 1
        x = model.run_section(x, params, cur, end_i, False)
        snapshots[rp] = x.clone()
        cur = end_i
    final_end = pass_end[total_passes - 1] + 1
    if cur < final_end:
        x = model.run_section(x, params, cur, final_end, False)

    # Apply per-row hidden guidance to hidden-mode rows before coda(h_R)
    x_main = x.clone() if need_hidden else x
    if need_hidden:
        for r, c in enumerate(row_cfgs):
            if c.mode == "hidden" and c.omega != 0.0:
                rp = max(1, min(c.ref_pass, total_passes - 1))
                hb_r = snapshots[rp][r : r + 1]
                if x_main.dim() == 4 and active_slots is not None:
                    diff = x_main[r : r + 1, :, :active_slots] - hb_r[:, :, :active_slots]
                    x_main[r : r + 1, :, :active_slots].add_(diff, alpha=c.omega)
                else:
                    diff = x_main[r : r + 1] - hb_r
                    x_main[r : r + 1].add_(diff, alpha=c.omega)
                _telemetry.record_hidden(x_main.shape[1], c.omega)

    if not need_logits:
        return model.run_section(x_main, params, coda_start, len(model.fwd_modules), False)

    # Build per-row reference input h_b for logits-mode rows (non-logits rows carry their own snapshot)
    default_rp = ref_passes[0]
    if len(ref_passes) == 1:
        h_b = snapshots[default_rp]
    else:
        h_b = snapshots[default_rp].clone()
        for r, c in enumerate(row_cfgs):
            if c.mode == "logits":
                rp = max(1, min(c.ref_pass, total_passes - 1))
                if rp != default_rp:
                    h_b[r : r + 1].copy_(snapshots[rp][r : r + 1])

    ref_params = {
        k: v for k, v in params.items()
        if k not in ("export_state_layers", "export_state_norm_keys", "export_states", "resid_pending", "hc_pending")
    }
    snap = _snapshot_coda_state(layout, params, seqlen=h_b.shape[1])
    z_b = model.run_section(h_b, ref_params, coda_start, len(model.fwd_modules), False)
    hc_flush(ref_params)
    ref_params.pop("resid_defer", None)
    ref_pending = ref_params.pop("resid_pending", None)
    if ref_pending is not None:
        z_b = z_b + ref_pending
    _restore_coda_state(snap)

    z_R = model.run_section(x_main, params, coda_start, len(model.fwd_modules), False)
    hc_flush(params)
    params.pop("resid_defer", None)
    pending = params.pop("resid_pending", None)
    if pending is not None:
        z_R = z_R + pending

    z_out = z_R.clone()
    for r, c in enumerate(row_cfgs):
        if c.mode == "logits":
            z_out[r : r + 1] = _combine_logits(z_R[r : r + 1], z_b[r : r + 1], c)
    return z_out
