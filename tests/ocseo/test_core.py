"""CPU acceptance tests for the DA-OCSEO kernels (proposal §2, §5, §6; supplement §3, §6)."""

import math

import pytest
import torch

from src.ocseo.core import (
    aux_loss_sum,
    aux_weights,
    direction,
    mean_mask,
    random_matched_mask,
    score_valid_mask,
    token_scores,
)


def _lp(probs):
    return torch.tensor(probs, dtype=torch.float64).log().view(1, 1, -1)


def _entropy(logits):
    lp = logits.log_softmax(-1)
    return -(lp.exp() * lp).sum(-1)


# --------------------------------------------------------------- §5 scores

def test_worked_example():
    # Proposal §5.1: p=(.7,.3), Q=(.2,.9) -> V=.41, q+=(.3415,.6585), C≈.1276
    p = torch.tensor([0.7, 0.3], dtype=torch.float64)
    Q = torch.tensor([0.2, 0.9], dtype=torch.float64)
    V = (p * Q).sum()
    assert V.item() == pytest.approx(0.41)
    q_plus = p * Q / V
    assert q_plus.tolist() == pytest.approx([0.3415, 0.6585], abs=1e-4)
    ids = torch.zeros(1, 1, dtype=torch.long)
    s = token_scores(_lp(p.tolist()), _lp(q_plus.tolist()), ids)
    assert s["alignment"].item() == pytest.approx(0.1276, abs=1e-3)

    Q_swapped = torch.tensor([0.9, 0.2], dtype=torch.float64)
    q_swapped = p * Q_swapped / (p * Q_swapped).sum()
    s2 = token_scores(_lp(p.tolist()), _lp(q_swapped.tolist()), ids)
    assert s2["alignment"].item() < 0


def test_alignment_identity():
    # Proposition: <grad_z V, e> = V * C with q+ = p*Q/V.
    torch.manual_seed(0)
    z = torch.randn(7, dtype=torch.float64, requires_grad=True)
    Q = torch.rand(7, dtype=torch.float64) * 0.9 + 0.05
    p = z.softmax(-1)
    V = (p * Q).sum()
    (grad_v,) = torch.autograd.grad(V, z)
    p = p.detach()
    H = -(p * p.log()).sum()
    e = -p * (p.log() + H)
    q_plus = p * Q / V.detach()
    C_manual = ((q_plus - p) * e).sum()
    assert (grad_v * e).sum().item() == pytest.approx((V.detach() * C_manual).item(), rel=1e-6)
    ids = torch.zeros(1, 1, dtype=torch.long)
    s = token_scores(p.log().view(1, 1, -1), q_plus.log().view(1, 1, -1), ids)
    assert s["alignment"].item() == pytest.approx(C_manual.item(), rel=1e-6)


def test_chunked_equals_dense():
    torch.manual_seed(1)
    B, T, V = 2, 37, 11
    old = torch.randn(B, T, V).log_softmax(-1)
    pos = torch.randn(B, T, V).log_softmax(-1)
    ids = torch.randint(0, V, (B, T))
    a = token_scores(old, pos, ids, chunk=5)
    b = token_scores(old, pos, ids, chunk=1000)
    # supplement dense reference (p.7 ocseo_core.scores)
    p, q = old, pos
    take = lambda x: x.gather(-1, ids[..., None]).squeeze(-1)
    H = -(p.exp() * p).sum(-1, keepdim=True)
    e = -p.exp() * (p + H)
    ref = dict(
        p0=take(q).exp(),
        kl=(q.exp() * (q - p)).sum(-1),
        alignment=((q.exp() - p.exp()) * e).sum(-1),
        old_lp=take(p),
    )
    for k in ("p0", "kl", "alignment", "old_lp"):
        assert torch.allclose(a[k], b[k], atol=1e-6), k
        assert torch.allclose(a[k], ref[k], atol=1e-6), k


def test_scores_no_grad():
    old = torch.randn(1, 3, 5, requires_grad=True)
    pos = torch.randn(1, 3, 5, requires_grad=True)
    ids = torch.zeros(1, 3, dtype=torch.long)
    s = token_scores(old.log_softmax(-1), pos.log_softmax(-1), ids)
    assert all(not v.requires_grad for v in s.values())


def test_nonfinite_scores_abstain():
    old = torch.randn(1, 3, 4).log_softmax(-1)
    pos = torch.randn(1, 3, 4).log_softmax(-1)
    pos[0, 1] = float("-inf")  # unusable teacher row
    ids = torch.zeros(1, 3, dtype=torch.long)
    s = token_scores(old, pos, ids)
    assert torch.isnan(s["alignment"][0, 1])
    mask = torch.ones(1, 3)
    rewards = torch.ones(1)
    valid = score_valid_mask(mask, rewards, None, s["p0"], s["alignment"])
    assert valid.tolist() == [[True, False, True]]
    d = direction(s["alignment"], "soft", 0.05, 0.01)
    assert d[0, 1].item() == 0.0
    w = aux_weights("da", valid, d, valid, mask.bool(), mask.bool(), 0.01, 0.01, 0.01)
    assert w[0, 1].item() == 0.0
    assert torch.isfinite(aux_loss_sum(torch.ones(1, 3), w))


# --------------------------------------------------------------- masks

def test_score_valid_mask_requires_success_and_teacher():
    mask = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 1, 1]])
    rewards = torch.tensor([1.0, 0.0, 1.0])
    avail = torch.tensor([True, True, False])
    s = torch.zeros(3, 3)
    v = score_valid_mask(mask, rewards, avail, s)
    assert v.tolist() == [[True, True, False], [False] * 3, [False] * 3]


def test_mean_mask_rule():
    s = torch.tensor([[1.0, 2.0, 3.0, 10.0, 100.0]])
    valid = torch.tensor([[True, True, True, True, False]])
    m = mean_mask(s, valid)
    assert m.tolist() == [[False, False, False, True, False]]


def test_random_matched_mask_counts():
    g = torch.Generator().manual_seed(0)
    ref = torch.tensor([[True, False, True, False, False], [False] * 5])
    valid = torch.tensor([[True, True, True, True, False], [True] * 5])
    m = random_matched_mask(ref, valid, g)
    assert m.sum(-1).tolist() == [2, 0]
    assert not (m & ~valid).any()


def test_direction_modes():
    c = torch.tensor([-0.2, -0.005, 0.0, 0.005, 0.2])
    assert torch.allclose(direction(c, "soft", 0.05, 0.01), torch.tanh(c / 0.05))
    assert direction(c, "hard", 0.05, 0.01).tolist() == [-1.0, -1.0, 0.0, 1.0, 1.0]
    assert direction(c, "deadzone", 0.05, 0.01).tolist() == [-1.0, 0.0, 0.0, 0.0, 1.0]
    with pytest.raises(ValueError):
        direction(c, "bogus", 0.05, 0.01)


# --------------------------------------------------------------- weights / loss

def test_aux_weights_table():
    I = torch.tensor([[True, False, True, False]])
    d = torch.tensor([[0.5, 0.7, -1.0, 0.2]])
    sv = torch.tensor([[True, True, True, False]])  # last position abstains
    succ = torch.tensor([[True, True, True, True]])
    allv = succ
    lam, a, b = 0.1, 0.2, 0.3
    plain = aux_weights("plain", I, d, sv, succ, allv, lam, a, b)
    assert plain[0].tolist() == pytest.approx([0.2, -0.3, 0.2, 0.0])
    da = aux_weights("da", I, d, sv, succ, allv, lam, a, b)
    assert da[0].tolist() == pytest.approx([-0.05, 0.0, 0.1, 0.0])
    hyb = aux_weights("da_hybrid", I, d, sv, succ, allv, lam, a, b)
    assert hyb[0].tolist() == pytest.approx([-0.05, -0.3, 0.1, 0.0])
    glob = aux_weights("global", I, d, sv, succ, allv, lam, a, b)
    assert glob[0].tolist() == pytest.approx([-0.1] * 4)
    with pytest.raises(ValueError):
        aux_weights("bogus", I, d, sv, succ, allv, lam, a, b)


def test_zero_strength_is_noop():
    logits = torch.randn(2, 4, 6, requires_grad=True)
    I = torch.ones(2, 4, dtype=torch.bool)
    d = torch.ones(2, 4)
    for act in ("plain", "da", "da_hybrid", "global"):
        w = aux_weights(act, I, d, I, I, I, 0.0, 0.0, 0.0)
        assert (w == 0).all()
        loss = aux_loss_sum(_entropy(logits), w)
        (g,) = torch.autograd.grad(loss, logits, allow_unused=True)
        assert g is None or (g == 0).all()


def test_all_fail_zero_aux():
    mask = torch.ones(2, 4)
    rewards = torch.zeros(2)
    s = torch.rand(2, 4)
    sv = score_valid_mask(mask, rewards, None, s)
    succ = mask.bool() & (rewards > 0)[:, None]
    I = mean_mask(s, sv)
    d = torch.ones(2, 4)
    for act in ("plain", "da", "da_hybrid"):
        assert (aux_weights(act, I, d, sv, succ, mask.bool(), 0.1, 0.1, 0.1) == 0).all()


def test_padding_invariance():
    torch.manual_seed(2)
    H = torch.rand(1, 4)
    w = torch.tensor([[0.1, -0.2, 0.0, 0.3]])
    base = aux_loss_sum(H, w)
    H_pad = torch.cat([torch.cat([H, torch.rand(1, 2)], 1), torch.rand(1, 6)], 0)
    w_pad = torch.zeros(2, 6)
    w_pad[0, :4] = w[0]
    assert aux_loss_sum(H_pad, w_pad).item() == pytest.approx(base.item())


def test_aux_loss_zero_numerator_global_denominator():
    H = torch.rand(2, 3)
    w = torch.zeros(2, 3)
    n_global = torch.tensor(0.0).clamp_min(1.0)
    val = aux_loss_sum(H, w) / n_global
    assert torch.isfinite(val) and val.item() == 0.0


def test_weights_are_detached_in_loss():
    logits = torch.randn(1, 2, 5, requires_grad=True)
    w = torch.tensor([[0.3, -0.4]], requires_grad=True)
    loss = aux_loss_sum(_entropy(logits), w)
    loss.backward()
    assert w.grad is None
    assert logits.grad is not None


def test_entropy_gradient_direction():
    torch.manual_seed(3)
    logits = torch.randn(1, 2, 6, requires_grad=True)
    I = torch.ones(1, 2, dtype=torch.bool)
    d = torch.tensor([[1.0, -1.0]])
    w = aux_weights("da", I, d, I, I, I, 1.0, 0.0, 0.0)
    H0 = _entropy(logits).detach()
    loss = aux_loss_sum(_entropy(logits), w)
    loss.backward()
    with torch.no_grad():
        H1 = _entropy(logits - 0.5 * logits.grad)
    assert H1[0, 0] > H0[0, 0]  # d>0: entropy increases
    assert H1[0, 1] < H0[0, 1]  # d<0: entropy decreases


def test_finite_grad_extreme_logits():
    logits = torch.tensor([[[1e4, -1e4, 0.0, 5.0]]], requires_grad=True)
    w = torch.tensor([[-0.01]])
    aux_loss_sum(_entropy(logits), w).backward()
    assert torch.isfinite(logits.grad).all()
    s = token_scores(logits.detach().log_softmax(-1), logits.detach().log_softmax(-1),
                     torch.zeros(1, 1, dtype=torch.long))
    assert all(torch.isfinite(v).all() for v in s.values())


# --------------------------------------------------------------- review fixes

def test_control_direction_flip_and_shuffle():
    from src.ocseo.core import control_direction

    d = torch.tensor([[0.9, -0.2, 0.5, 0.0, -0.7, 0.3]])
    sel = torch.tensor([[True, True, True, False, True, True]])
    assert torch.equal(control_direction(d, sel, "none", torch.Generator()), d)
    assert torch.equal(control_direction(d, sel, "flip", torch.Generator()), -d)
    sh = control_direction(d, sel, "shuffle", torch.Generator().manual_seed(3))
    assert torch.equal(sh.abs(), d.abs())  # magnitudes kept in place
    assert (sh[sel] > 0).sum() == (d[sel] > 0).sum()  # sign multiset kept
    assert sh[0, 3] == 0  # unselected untouched
    import pytest as _pt
    with _pt.raises(ValueError):
        control_direction(d, sel, "bogus", torch.Generator())


def test_token_scores_entropy_is_old_policy_entropy():
    torch.manual_seed(3)
    old = torch.randn(2, 9, 7).log_softmax(-1)
    pos = torch.randn(2, 9, 7).log_softmax(-1)
    ids = torch.randint(0, 7, (2, 9))
    s = token_scores(old, pos, ids, chunk=4)
    H = -(old.exp() * old).sum(-1)
    assert torch.allclose(s["entropy"], H, atol=1e-6)
