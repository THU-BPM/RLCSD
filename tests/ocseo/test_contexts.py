"""Success-context assignment for ocseo (keep-all, never filters rollouts)."""

import random

from src.ocseo.contexts import assign_sibling_sources, context_mode


def test_assign_excludes_self():
    uids = ["a"] * 4
    rewards = [1.0, 1.0, 0.0, 1.0]
    src = assign_sibling_sources(uids, rewards, random.Random(0))
    for i, s in enumerate(src):
        assert s is not None and s != i and rewards[s] > 0


def test_single_success_abstains_keeps_all():
    src = assign_sibling_sources(["g"] * 3, [1.0, 0.0, 0.0], random.Random(0))
    assert len(src) == 3
    assert src == [None, 0, 0]


def test_no_success_group_all_none():
    src = assign_sibling_sources(["x", "x", "y", "y"], [0.0, 0.0, 1.0, 1.0], random.Random(0))
    assert src[:2] == [None, None]
    assert src[2] == 3 and src[3] == 2


def test_deterministic_with_seed():
    uids = ["a"] * 8
    rewards = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    assert assign_sibling_sources(uids, rewards, random.Random(7)) == assign_sibling_sources(
        uids, rewards, random.Random(7))


def test_context_mode():
    assert context_mode("global", "gt_cot") == "none"
    assert context_mode("da", "gt_cot") == "gt_cot"
    assert context_mode("plain", "self_rollout") == "self_rollout"
