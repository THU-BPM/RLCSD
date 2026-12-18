"""Framework-neutral DA-OCSEO kernels.

Adapted from the implementation supplement (09_DA_OCSEO, pp. 7-8). Inputs are
aligned response positions: ``[B, T, V]`` normalized log-probabilities for the
frozen rollout policy p_t = pi_old(.|h_t) and the success-conditioned proxy
q+_t (pi_old prompted with a verified success context), ``[B, T]`` token ids and
masks, ``[B]`` binary rewards.

Every score, mask and direction here is a frozen statistic: computed without
gradient and detached before it multiplies the *current* differentiable
entropy (proposal §3, "all masks, direction coefficients and teacher scores
are detached before actor optimization").
"""

from __future__ import annotations

import torch

SCORES = {"p0", "kl", "random", "none"}
ACTUATORS = {"plain", "da", "da_hybrid", "global"}
DIRECTIONS = {"soft", "hard", "deadzone"}
DIRECTION_CONTROLS = {"none", "flip", "shuffle"}


def _xlogy_from_logs(prob: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
    """prob * logp with the 0 * (-inf) = 0 convention."""
    return torch.where(prob > 0, prob * logp, torch.zeros_like(prob))


@torch.no_grad()
def token_scores(
    old_log_probs: torch.Tensor,
    pos_log_probs: torch.Tensor,
    ids: torch.Tensor,
    chunk: int = 256,
) -> dict[str, torch.Tensor]:
    """Per-token frozen scores, reduced over the vocabulary in position chunks.

    Returns ``[B, T]`` tensors:
      p0        = q+_t(y_t)                         (proposal §2, P0 score)
      kl        = KL(q+_t || p_t)                   (KL selective-entropy score)
      alignment = C_t = <q+_t - p_t, e_t>,  e_t = -p_t ⊙ (log p_t + H(p_t))   (§5)
      old_lp    = log p_t(y_t)                      (parity check vs old_log_probs)
      entropy   = H(p_t)                            (frozen; for the d>0 / d<0 entropy split)

    Positions whose p or q+ row is not a finite distribution, and any
    non-finite result, are NaN so that callers abstain there.
    """
    if old_log_probs.shape != pos_log_probs.shape:
        raise ValueError(f"shape mismatch: {tuple(old_log_probs.shape)} vs {tuple(pos_log_probs.shape)}")
    if ids.shape != old_log_probs.shape[:-1]:
        raise ValueError(f"ids shape {tuple(ids.shape)} does not match {tuple(old_log_probs.shape[:-1])}")
    dtype = torch.promote_types(old_log_probs.dtype, torch.float32)
    T = old_log_probs.shape[1]
    chunk = max(int(chunk), 1)
    pieces: dict[str, list[torch.Tensor]] = {k: [] for k in ("p0", "kl", "alignment", "old_lp", "entropy")}
    for start in range(0, T, chunk):
        sl = slice(start, min(start + chunk, T))
        lp = old_log_probs[:, sl].detach().to(dtype)
        lq = pos_log_probs[:, sl].detach().to(dtype)
        idx = ids[:, sl].long().unsqueeze(-1)
        p, q = lp.exp(), lq.exp()
        H = -_xlogy_from_logs(p, lp).sum(-1, keepdim=True)
        e = torch.where(p > 0, -p * (lp + H), torch.zeros_like(p))
        kl = torch.where(q > 0, q * (lq - lp), torch.zeros_like(q)).sum(-1)
        out = {
            "p0": lq.gather(-1, idx).squeeze(-1).exp(),
            "kl": kl,
            "alignment": ((q - p) * e).sum(-1),
            "old_lp": lp.gather(-1, idx).squeeze(-1),
            "entropy": H.squeeze(-1),
        }
        row_ok = torch.isfinite(torch.logsumexp(lp, -1)) & torch.isfinite(torch.logsumexp(lq, -1))
        for k, v in out.items():
            ok = row_ok & torch.isfinite(v)
            pieces[k].append(torch.where(ok, v, torch.full_like(v, float("nan"))))
    return {k: torch.cat(v, dim=1) for k, v in pieces.items()}


@torch.no_grad()
def score_valid_mask(response_mask, rewards, teacher_available, *scores) -> torch.Tensor:
    """Positions with a usable score: valid response token, successful rollout
    (R == 1), teacher context available, every given score finite."""
    valid = response_mask.bool() & (rewards > 0).view(-1, 1)
    if teacher_available is not None:
        valid = valid & teacher_available.bool().view(-1, 1)
    for s in scores:
        valid = valid & torch.isfinite(s)
    return valid


@torch.no_grad()
def mean_mask(score: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """P0 rule (proposal §2): I_t = 1[s_t > mean of s over the trajectory's valid positions]."""
    valid = valid.bool()
    s = score.masked_fill(~valid, 0)
    mean = s.sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)
    return (score > mean) & valid


@torch.no_grad()
def random_matched_mask(reference_mask: torch.Tensor, valid: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Random-mask arm: per row, as many positions as ``reference_mask`` selects,
    drawn uniformly among ``valid`` positions."""
    out = torch.zeros_like(valid, dtype=torch.bool)
    counts = (reference_mask.bool() & valid.bool()).sum(-1).tolist()
    for i, k in enumerate(counts):
        if k == 0:
            continue
        ix = valid[i].nonzero().flatten()
        perm = torch.randperm(len(ix), generator=generator)[:k]
        out[i, ix[perm.to(ix.device)]] = True
    return out


@torch.no_grad()
def direction(alignment: torch.Tensor, mode: str, tau: float, deadzone: float) -> torch.Tensor:
    """Frozen entropy direction d_t from the alignment C_t (proposal §5/§6).

    soft: tanh(C/tau); hard: sign(C); deadzone: sign(C)·1[|C| > deadzone].
    NaN (abstained) alignments give 0.
    """
    c = torch.nan_to_num(alignment if alignment.is_floating_point() else alignment.float(), nan=0.0)
    if mode == "soft":
        d = torch.tanh(c / tau)
    elif mode == "hard":
        d = torch.sign(c)
    elif mode == "deadzone":
        d = torch.sign(c) * (c.abs() > deadzone)
    else:
        raise ValueError(f"unknown direction mode {mode!r}; expected one of {sorted(DIRECTIONS)}")
    return d.detach()


@torch.no_grad()
def control_direction(d: torch.Tensor, selected: torch.Tensor, control: str, generator: torch.Generator) -> torch.Tensor:
    """Falsification controls for the direction (does the SIGN of C carry information?).

    none    : d unchanged
    flip    : -d (sharpest test: should hurt if the sign is informative)
    shuffle : keep |d| at every selected position, randomly permute the signs among
              the selected positions of the batch (same sign counts, same strength)
    """
    if control == "none":
        return d
    if control == "flip":
        return -d
    if control == "shuffle":
        out = d.clone()
        sel = selected.bool()
        signs = torch.sign(d[sel])
        perm = torch.randperm(signs.numel(), generator=generator).to(signs.device)
        out[sel] = d[sel].abs() * signs[perm]
        return out
    raise ValueError(f"unknown direction control {control!r}; expected one of {sorted(DIRECTION_CONTROLS)}")


@torch.no_grad()
def aux_weights(actuator, mask, direction, score_valid, success_valid, all_valid, lam, alpha, beta) -> torch.Tensor:
    """Per-token frozen coefficient w_t of the auxiliary term sum_t w_t·H_t.

    plain     : alpha·I − beta·(1−I) on score-valid tokens   (proposal §2, R(I))
    da        : −lam·I·d                                      (proposal §6)
    da_hybrid : −lam·I·d − beta·(1−I) on score-valid tokens   (supplement kernel)
    global    : −lam on every valid token of every rollout    (global entropy arm)

    Score-invalid positions abstain (weight 0) except under ``global``.
    """
    sv = score_valid.bool() & success_valid.bool()
    I = mask.bool() & sv
    N = sv & ~I
    d = direction.detach() if direction.is_floating_point() else direction.detach().float()
    if actuator == "plain":
        w = alpha * I.to(d.dtype) - beta * N.to(d.dtype)
    elif actuator == "da":
        w = -lam * I.to(d.dtype) * d
    elif actuator == "da_hybrid":
        w = -lam * I.to(d.dtype) * d - beta * N.to(d.dtype)
    elif actuator == "global":
        w = -lam * all_valid.bool().to(d.dtype)
    else:
        raise ValueError(f"unknown actuator {actuator!r}; expected one of {sorted(ACTUATORS)}")
    return w.detach()


def aux_loss_sum(entropy: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Numerator of the auxiliary loss: sum_t w_t·H_t with w detached.

    ``entropy`` must be the CURRENT differentiable entropy of pi_theta; the
    caller divides by the global token count of the relevant set.
    """
    return (weights.detach().to(entropy.dtype) * entropy).sum()
