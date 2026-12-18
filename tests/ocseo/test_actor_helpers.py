"""Tests for the actor-side glue (src/ocseo/actor.py) that dp_actor.py calls."""

import math

import pytest
import torch

from src.ocseo.actor import (
    OcseoSettings,
    aux_denominator,
    build_frozen_targets,
    ocseo_metrics,
)


def _scores(B, T, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "p0": torch.rand(B, T, generator=g),
        "kl": torch.rand(B, T, generator=g),
        "alignment": torch.randn(B, T, generator=g) * 0.1,
        "old_lp": -torch.rand(B, T, generator=g),
    }


def test_settings_validation():
    with pytest.raises(ValueError):
        OcseoSettings.from_config({"ocseo_actuator": "bogus"})
    with pytest.raises(ValueError):
        OcseoSettings.from_config({"ocseo_score": "bogus"})
    with pytest.raises(ValueError):
        OcseoSettings.from_config({"ocseo_direction": "bogus"})
    with pytest.raises(ValueError):
        OcseoSettings.from_config({"ocseo_teacher": "bogus"})
    assert OcseoSettings.from_config({"ocseo_actuator": "global"}).needs_scores is False
    s = OcseoSettings.from_config({})
    assert (s.score, s.actuator, s.direction, s.teacher) == ("p0", "da", "soft", "rollout")
    assert (s.lam, s.alpha, s.beta, s.tau, s.deadzone) == (0.01, 0.01, 0.01, 0.05, 0.01)
    assert s.needs_scores is True


def test_settings_from_object_config_and_none_values():
    class Cfg:
        ocseo_lambda = 0.5
        ocseo_tau = None  # None falls back to default

    s = OcseoSettings.from_config(Cfg())
    assert s.lam == 0.5 and s.tau == 0.05


def test_build_frozen_targets_da_masked():
    B, T = 2, 6
    sc = _scores(B, T)
    mask = torch.ones(B, T)
    rewards = torch.tensor([1.0, 0.0])
    avail = torch.tensor([True, True])
    st = OcseoSettings.from_config({"ocseo_lambda": 0.2})
    out = build_frozen_targets(sc, mask, rewards, avail, st, torch.Generator().manual_seed(0))
    sel = out["ocseo_selected"]
    p0 = sc["p0"][0]
    assert sel[0].tolist() == (p0 > p0.mean()).tolist()
    assert not sel[1].any()
    expected = -0.2 * torch.tanh(sc["alignment"][0] / 0.05) * sel[0]
    assert torch.allclose(out["ocseo_weight"][0], expected)
    assert (out["ocseo_weight"][1] == 0).all()
    assert not out["ocseo_weight"].requires_grad


def test_single_success_abstains_keeps_all():
    B, T = 3, 4
    sc = _scores(B, T)
    mask = torch.ones(B, T)
    rewards = torch.tensor([1.0, 0.0, 0.0])
    avail = torch.tensor([False, True, True])  # the lone success has no sibling
    for actuator in ("plain", "da", "da_hybrid"):
        st = OcseoSettings.from_config({"ocseo_actuator": actuator})
        out = build_frozen_targets(sc, mask, rewards, avail, st, torch.Generator().manual_seed(0))
        assert out["ocseo_weight"].shape == (B, T)
        assert (out["ocseo_weight"] == 0).all()
        assert not out["ocseo_score_valid"].any()


def test_global_actuator_weights_all_rollouts():
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    rewards = torch.tensor([1.0, 0.0])
    st = OcseoSettings.from_config({"ocseo_actuator": "global", "ocseo_lambda": 0.3})
    out = build_frozen_targets(None, mask, rewards, None, st, torch.Generator().manual_seed(0))
    assert torch.allclose(out["ocseo_weight"], -0.3 * mask.float())


def test_none_mask_is_everywhere_on_score_valid():
    B, T = 1, 5
    sc = _scores(B, T)
    mask = torch.tensor([[1, 1, 1, 1, 0]])
    st = OcseoSettings.from_config({"ocseo_score": "none"})
    out = build_frozen_targets(sc, mask, torch.ones(1), torch.ones(1, dtype=torch.bool), st,
                               torch.Generator().manual_seed(0))
    assert out["ocseo_selected"].tolist() == [[True, True, True, True, False]]


def test_random_mask_matches_p0_count():
    B, T = 2, 20
    sc = _scores(B, T, seed=4)
    mask = torch.ones(B, T)
    rewards = torch.ones(B)
    avail = torch.ones(B, dtype=torch.bool)
    p0 = build_frozen_targets(sc, mask, rewards, avail, OcseoSettings.from_config({"ocseo_actuator": "plain"}),
                              torch.Generator().manual_seed(0))
    rnd = build_frozen_targets(sc, mask, rewards, avail,
                               OcseoSettings.from_config({"ocseo_actuator": "plain", "ocseo_score": "random"}),
                               torch.Generator().manual_seed(0))
    assert p0["ocseo_selected"].sum(-1).tolist() == rnd["ocseo_selected"].sum(-1).tolist()


def test_aux_denominator_single_process():
    m = torch.tensor([[True, False], [False, False]])
    assert aux_denominator(m).item() == 1.0
    assert aux_denominator(torch.zeros(2, 2, dtype=torch.bool)).item() == 1.0
    assert aux_denominator(torch.ones(2, 3, dtype=torch.bool)).item() == 6.0


def test_metrics_keys():
    B, T = 2, 5
    sc = _scores(B, T)
    mask = torch.ones(B, T)
    rewards = torch.tensor([1.0, 0.0])
    avail = torch.ones(B, dtype=torch.bool)
    st = OcseoSettings.from_config({})
    out = build_frozen_targets(sc, mask, rewards, avail, st, torch.Generator().manual_seed(0))
    m = ocseo_metrics(out, mask, rewards, old_log_probs=sc["old_lp"] + 0.01, old_lp_check=sc["old_lp"])
    for k in ("ocseo/selected_frac", "ocseo/abstain_frac", "ocseo/success_token_frac",
              "ocseo/alignment_mean", "ocseo/abs_alignment_p50", "ocseo/dir_pos_frac",
              "ocseo/dir_neg_frac", "ocseo/old_lp_parity_mean", "ocseo/old_lp_parity_max"):
        assert k in m, k
        assert math.isfinite(m[k]), k
    assert m["ocseo/success_token_frac"] == pytest.approx(0.5)
    assert m["ocseo/old_lp_parity_mean"] == pytest.approx(0.01, abs=1e-5)


def test_metrics_finite_when_nothing_scored():
    mask = torch.ones(2, 3)
    rewards = torch.zeros(2)
    st = OcseoSettings.from_config({})
    out = build_frozen_targets(_scores(2, 3), mask, rewards, None, st, torch.Generator().manual_seed(0))
    m = ocseo_metrics(out, mask, rewards)
    assert all(math.isfinite(v) for v in m.values())


def test_batch_median_tau():
    B, T = 2, 6
    sc = _scores(B, T)
    mask = torch.ones(B, T)
    rewards = torch.ones(B)
    avail = torch.ones(B, dtype=torch.bool)
    st = OcseoSettings.from_config({"ocseo_tau_mode": "batch_median", "ocseo_score": "none", "ocseo_lambda": 1.0})
    out = build_frozen_targets(sc, mask, rewards, avail, st, torch.Generator().manual_seed(0))
    tau = sc["alignment"].abs().median()
    assert out["ocseo_tau"].item() == pytest.approx(tau.item(), rel=1e-6)
    assert torch.allclose(out["ocseo_direction"], torch.tanh(sc["alignment"] / tau), atol=1e-6)
    with pytest.raises(ValueError):
        OcseoSettings.from_config({"ocseo_tau_mode": "bogus"})


def test_direction_control_flip_negates_weights():
    B, T = 1, 8
    sc = _scores(B, T)
    mask, rewards, avail = torch.ones(B, T), torch.ones(B), torch.ones(B, dtype=torch.bool)
    base = build_frozen_targets(sc, mask, rewards, avail, OcseoSettings.from_config({}), torch.Generator())
    flip = build_frozen_targets(sc, mask, rewards, avail,
                                OcseoSettings.from_config({"ocseo_direction_control": "flip"}), torch.Generator())
    assert torch.allclose(flip["ocseo_weight"], -base["ocseo_weight"])


def test_weight_mass_metric():
    B, T = 2, 4
    sc = _scores(B, T)
    mask, rewards, avail = torch.ones(B, T), torch.tensor([1.0, 0.0]), torch.ones(B, dtype=torch.bool)
    out = build_frozen_targets(sc, mask, rewards, avail, OcseoSettings.from_config({"ocseo_actuator": "plain"}),
                               torch.Generator())
    m = ocseo_metrics(out, mask, rewards)
    # plain: every score-valid success token carries |w| = 0.01; N = success tokens = 4
    assert m["ocseo/weight_mass"] == pytest.approx(0.01)
    assert "ocseo/tau" in m


def test_batch_p90_tau():
    """Smoke run: median|C| ~ 1e-6 (noise) while p90|C| ~ 0.07 — the DA arms use p90."""
    B, T = 2, 50
    sc = _scores(B, T)
    mask, rewards, avail = torch.ones(B, T), torch.ones(B), torch.ones(B, dtype=torch.bool)
    st = OcseoSettings.from_config({"ocseo_tau_mode": "batch_p90", "ocseo_score": "none", "ocseo_lambda": 1.0})
    out = build_frozen_targets(sc, mask, rewards, avail, st, torch.Generator().manual_seed(0))
    tau = sc["alignment"].abs().flatten().quantile(0.9)
    assert out["ocseo_tau"].item() == pytest.approx(tau.item(), rel=1e-5)
    assert torch.allclose(out["ocseo_direction"], torch.tanh(sc["alignment"] / tau), atol=1e-6)


def test_entropy_split_metrics():
    """Mean frozen old-policy entropy on selected tokens with d > 0 and with d < 0."""
    B, T = 1, 6
    sc = _scores(B, T)
    sc["alignment"] = torch.tensor([[0.2, -0.2, 0.3, -0.1, 0.4, -0.3]])
    sc["entropy"] = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    mask, rewards, avail = torch.ones(B, T), torch.ones(B), torch.ones(B, dtype=torch.bool)
    st = OcseoSettings.from_config({"ocseo_score": "none", "ocseo_lambda": 1.0})
    out = build_frozen_targets(sc, mask, rewards, avail, st, torch.Generator().manual_seed(0))
    m = ocseo_metrics(out, mask, rewards)
    assert m["ocseo/entropy_dpos_mean"] == pytest.approx(3.0)
    assert m["ocseo/entropy_dneg_mean"] == pytest.approx(4.0)
    assert m["ocseo/entropy_selected_mean"] == pytest.approx(3.5)


def test_entropy_split_metrics_absent_scores_are_zero():
    mask, rewards = torch.ones(1, 3), torch.ones(1)
    out = build_frozen_targets(None, mask, rewards, None,
                               OcseoSettings.from_config({"ocseo_actuator": "global"}), torch.Generator())
    m = ocseo_metrics(out, mask, rewards)
    assert m["ocseo/entropy_dpos_mean"] == 0.0 and m["ocseo/entropy_dneg_mean"] == 0.0
