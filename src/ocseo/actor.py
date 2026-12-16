"""Actor-side glue for DA-OCSEO, kept free of veRL imports so it is CPU-testable.

dp_actor.py calls these in this order (proposal §6 "Training order",
supplement §4 C-D):
  1. OcseoSettings.from_config(actor_config.policy_loss)
  2. scoring pass (dp_actor) -> core.token_scores per micro-batch
  3. build_frozen_targets(...)  -> detached per-token weights stored in the batch
  4. per minibatch: aux_denominator(...) ; per micro-batch:
     core.aux_loss_sum(current_entropy, weight) / denominator * dp_size
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .core import (
    ACTUATORS,
    DIRECTION_CONTROLS,
    DIRECTIONS,
    SCORES,
    aux_weights,
    control_direction,
    direction,
    mean_mask,
    random_matched_mask,
    score_valid_mask,
)

TEACHERS = {"rollout", "fixed"}
TAU_MODES = {"fixed", "batch_median", "batch_p90"}

_DEFAULTS = {
    "ocseo_score": "p0",
    "ocseo_actuator": "da",
    "ocseo_direction": "soft",
    "ocseo_direction_control": "none",
    "ocseo_tau_mode": "fixed",
    "ocseo_teacher": "rollout",
    "ocseo_lambda": 0.01,
    "ocseo_alpha": 0.01,
    "ocseo_beta": 0.01,
    "ocseo_tau": 0.05,
    "ocseo_deadzone": 0.01,
    "ocseo_score_chunk": 256,
    "ocseo_score_micro_batch_size": 1,
    "ocseo_seed": 0,
}


def _get(cfg, key):
    if cfg is None:
        value = None
    elif isinstance(cfg, dict) or hasattr(cfg, "get"):
        value = cfg.get(key, None)
    else:
        value = getattr(cfg, key, None)
    return _DEFAULTS[key] if value is None else value


@dataclass(frozen=True)
class OcseoSettings:
    score: str
    actuator: str
    direction: str
    direction_control: str
    tau_mode: str
    teacher: str
    lam: float
    alpha: float
    beta: float
    tau: float
    deadzone: float
    score_chunk: int
    score_micro_batch_size: int
    seed: int

    @classmethod
    def from_config(cls, cfg) -> "OcseoSettings":
        s = cls(
            score=str(_get(cfg, "ocseo_score")),
            actuator=str(_get(cfg, "ocseo_actuator")),
            direction=str(_get(cfg, "ocseo_direction")),
            direction_control=str(_get(cfg, "ocseo_direction_control")),
            tau_mode=str(_get(cfg, "ocseo_tau_mode")),
            teacher=str(_get(cfg, "ocseo_teacher")),
            lam=float(_get(cfg, "ocseo_lambda")),
            alpha=float(_get(cfg, "ocseo_alpha")),
            beta=float(_get(cfg, "ocseo_beta")),
            tau=float(_get(cfg, "ocseo_tau")),
            deadzone=float(_get(cfg, "ocseo_deadzone")),
            score_chunk=int(_get(cfg, "ocseo_score_chunk")),
            score_micro_batch_size=int(_get(cfg, "ocseo_score_micro_batch_size")),
            seed=int(_get(cfg, "ocseo_seed")),
        )
        for name, value, allowed in (
            ("ocseo_score", s.score, SCORES),
            ("ocseo_actuator", s.actuator, ACTUATORS),
            ("ocseo_direction", s.direction, DIRECTIONS),
            ("ocseo_teacher", s.teacher, TEACHERS),
            ("ocseo_direction_control", s.direction_control, DIRECTION_CONTROLS),
            ("ocseo_tau_mode", s.tau_mode, TAU_MODES),
        ):
            if value not in allowed:
                raise ValueError(f"{name}={value!r}; expected one of {sorted(allowed)}")
        if s.tau <= 0:
            raise ValueError("ocseo_tau must be > 0")
        if min(s.lam, s.alpha, s.beta) < 0:
            raise ValueError("ocseo_lambda/alpha/beta must be >= 0")
        if s.score_chunk < 1 or s.score_micro_batch_size < 1:
            raise ValueError("ocseo_score_chunk and ocseo_score_micro_batch_size must be >= 1")
        return s

    @property
    def needs_scores(self) -> bool:
        """Global entropy needs neither teacher context nor a scoring pass."""
        return self.actuator != "global"


def _quantile(v: torch.Tensor, q: float) -> torch.Tensor:
    """Linear-interpolated quantile (torch.quantile semantics) without its 16M-element limit."""
    v = v.flatten().float().sort().values
    pos = q * (v.numel() - 1)
    lo, hi = int(pos), min(int(pos) + 1, v.numel() - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


@torch.no_grad()
def build_frozen_targets(scores, response_mask, rewards, teacher_available, settings: OcseoSettings,
                         generator: torch.Generator) -> dict[str, torch.Tensor]:
    """Turn frozen scores into detached per-token auxiliary weights.

    Returns [B, T] tensors: ocseo_weight (w_t, multiplies current entropy),
    ocseo_selected (I_t), ocseo_score_valid, ocseo_alignment (NaN -> 0),
    ocseo_direction (d_t).
    """
    mask = response_mask.bool()
    rewards = rewards.view(-1).to(mask.device)
    success = mask & (rewards > 0).view(-1, 1)
    zeros = torch.zeros(mask.shape, dtype=torch.float32, device=mask.device)

    if settings.actuator == "global":
        w = aux_weights("global", mask, zeros, mask, mask, mask, settings.lam, settings.alpha, settings.beta)
        return {
            "ocseo_weight": w.float(),
            "ocseo_selected": mask.clone(),
            "ocseo_score_valid": torch.zeros_like(mask),
            "ocseo_alignment": zeros.clone(),
            "ocseo_direction": zeros.clone(),
            "ocseo_aux_mask": mask.clone(),
            "ocseo_tau": torch.tensor(float(settings.tau)),
            "ocseo_entropy": zeros.clone(),
        }

    if scores is None:
        raise ValueError(f"ocseo actuator {settings.actuator!r} requires frozen scores")
    p0, kl, align = (scores[k].float().to(mask.device) for k in ("p0", "kl", "alignment"))
    valid = score_valid_mask(mask, rewards, teacher_available, p0, kl, align)

    if settings.score == "p0":
        selected = mean_mask(p0, valid)
    elif settings.score == "kl":
        selected = mean_mask(kl, valid)
    elif settings.score == "random":
        selected = random_matched_mask(mean_mask(p0, valid), valid, generator)
    else:  # "none": everywhere
        selected = valid.clone()

    if settings.tau_mode == "batch_median" and valid.any():
        # Frozen per-batch scale: tanh(C / median|C|) puts the typical token at d ≈ ±0.76.
        tau = align[valid].abs().median().clamp_min(1e-12)
    elif settings.tau_mode == "batch_p90" and valid.any():
        # |C| is heavy-tailed (1-GPU smoke: median ~1e-6, p90 ~0.07): scale by the p90 so
        # large-|C| tokens get |d| ~ 0.76 and noise-level C gets d ~ 0.
        tau = _quantile(align[valid].abs(), 0.9).clamp_min(1e-12)
    else:
        tau = torch.tensor(float(settings.tau))
    if settings.actuator in ("da", "da_hybrid"):
        d = direction(torch.where(valid, align, torch.full_like(align, float("nan"))),
                      settings.direction, float(tau), settings.deadzone).float()
        d = control_direction(d, selected & valid, settings.direction_control, generator)
    else:
        d = zeros.clone()
    w = aux_weights(settings.actuator, selected, d, valid, success, mask,
                    settings.lam, settings.alpha, settings.beta)
    return {
        "ocseo_weight": w.float(),
        "ocseo_selected": selected,
        "ocseo_score_valid": valid,
        "ocseo_alignment": torch.where(valid, align, zeros),
        "ocseo_direction": d,
        "ocseo_aux_mask": success,
        "ocseo_tau": tau.detach().float().cpu(),
        "ocseo_entropy": torch.where(valid, scores["entropy"].float().to(mask.device), zeros)
        if "entropy" in scores else zeros.clone(),
    }


@torch.no_grad()
def aux_denominator(local_mask: torch.Tensor, dp_group=None) -> torch.Tensor:
    """Global token count for <.>_+ : summed over data-parallel ranks, >= 1."""
    count = local_mask.bool().sum().to(torch.float32)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.SUM, group=dp_group)
    return count.clamp_min(1.0)


def _frac(num, den) -> float:
    den = float(den)
    return float(num) / den if den > 0 else 0.0


@torch.no_grad()
def ocseo_metrics(targets, response_mask, rewards, old_log_probs=None, old_lp_check=None) -> dict[str, float]:
    """Proposal §6 logging: selected fraction, abstention, direction signs, |C|, parity."""
    mask = response_mask.bool()
    success = mask & (rewards.view(-1) > 0).view(-1, 1).to(mask.device)
    valid = targets["ocseo_score_valid"].bool()
    selected = targets["ocseo_selected"].bool() & (valid if valid.any() else mask)
    d = targets["ocseo_direction"]
    align = targets["ocseo_alignment"][valid].float()
    m = {
        "ocseo/selected_frac": _frac(selected.sum(), valid.sum() if valid.any() else mask.sum()),
        "ocseo/abstain_frac": _frac((success & ~valid).sum(), success.sum()),
        "ocseo/success_token_frac": _frac(success.sum(), mask.sum()),
        "ocseo/score_valid_tokens": float(valid.sum()),
        "ocseo/alignment_mean": float(align.mean()) if align.numel() else 0.0,
        "ocseo/abs_alignment_p50": float(align.abs().median()) if align.numel() else 0.0,
        "ocseo/abs_alignment_p90": float(_quantile(align.abs(), 0.9)) if align.numel() else 0.0,
        "ocseo/dir_pos_frac": _frac(((d > 0) & selected).sum(), selected.sum()),
        "ocseo/dir_neg_frac": _frac(((d < 0) & selected).sum(), selected.sum()),
        "ocseo/weight_abs_mean": float(targets["ocseo_weight"][mask].abs().mean()) if mask.any() else 0.0,
        # Effective entropy-gradient mass sum|w| / N (compare arms' strengths).
        "ocseo/weight_mass": _frac(targets["ocseo_weight"].abs().sum(), targets["ocseo_aux_mask"].sum()),
        "ocseo/tau": float(targets["ocseo_tau"]),
    }
    # Frozen old-policy entropy on selected tokens, split by the sign of d: the mechanism
    # check (DA should raise entropy where d > 0 and lower it where d < 0 over training).
    ent = targets.get("ocseo_entropy")
    for name, sel in (("dpos", selected & (d > 0)), ("dneg", selected & (d < 0)), ("selected", selected & valid)):
        m[f"ocseo/entropy_{name}_mean"] = float(ent[sel].mean()) if ent is not None and sel.any() else 0.0
    if old_log_probs is not None and old_lp_check is not None:
        diff = (old_lp_check.float() - old_log_probs.float().to(old_lp_check.device)).abs()
        ok = mask.to(diff.device) & torch.isfinite(diff)
        m["ocseo/old_lp_parity_mean"] = float(diff[ok].mean()) if ok.any() else 0.0
        m["ocseo/old_lp_parity_max"] = float(diff[ok].max()) if ok.any() else 0.0
    return m
