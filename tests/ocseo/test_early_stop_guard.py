"""Early-stop guard for the da_masked pilot run, compared step by step with the grpo run."""

import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("guard", ROOT / "scripts" / "ocseo_early_stop_guard.py")
g = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(g)


def _rows(n, entropy=0.3, reward=0.5, start=1):
    return {s: {"entropy": entropy, "reward": reward} for s in range(start, start + n)}


def test_parse_steps_reads_entropy_and_reward():
    log = ("x step:1 - actor/entropy:0.29 - critic/score/mean:0.25 - y\n"
           "x step:2 - actor/entropy:np.float64(0.31) - critic/score/mean:np.float64(0.5)\n"
           "x step:3 - actor/entropy:0.30\n")  # no reward: skipped
    assert g.parse_steps(log) == {1: {"entropy": 0.29, "reward": 0.25}, 2: {"entropy": 0.31, "reward": 0.5}}


def test_no_stop_when_runs_match():
    assert g.decide(_rows(50), _rows(50)) is None


def test_stop_when_entropy_doubles_over_last_10_steps():
    da = _rows(30)
    for s in range(21, 31):
        da[s]["entropy"] = 0.61
    reason = g.decide(_rows(30), da)
    assert reason and "entropy" in reason


def test_entropy_spike_shorter_than_window_does_not_stop():
    da = _rows(30)
    for s in range(26, 31):  # 5 steps at 2.5x, 5 at 1x -> window mean 1.75x, below the 2x limit
        da[s]["entropy"] = 0.75
    for s in range(21, 26):
        da[s]["entropy"] = 0.3
    assert g.decide(_rows(30), da) is None


def test_stop_when_reward_lags_by_more_than_0_15_over_20_steps():
    reason = g.decide(_rows(40, reward=0.5), _rows(40, reward=0.3))
    assert reason and "reward" in reason
    assert g.decide(_rows(40, reward=0.5), _rows(40, reward=0.36)) is None


def test_needs_enough_matched_steps():
    # only 15 matched steps: the reward rule (20) cannot fire, the entropy rule (10) can
    assert g.decide(_rows(15, reward=0.9), _rows(15, reward=0.1)) is None
    assert g.decide(_rows(15), _rows(15, entropy=0.7)) is not None
    # da steps that grpo never reached are ignored
    assert g.decide(_rows(5), _rows(40, entropy=0.7, start=6)) is None
