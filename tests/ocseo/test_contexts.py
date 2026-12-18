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


def test_teacher_truncated_flags():
    from src.ocseo.contexts import teacher_truncated

    # budget 10: prompt may use 10 - response tokens
    assert teacher_truncated([4, 7, 3], [6, 6, 7], 10) == [False, True, False]
    assert teacher_truncated([1], [12], 10) == [True]


def test_sibling_context_uses_real_answer():
    from src.ocseo.contexts import sibling_context_triples

    triples = sibling_context_triples(["P"] * 3, ["42"] * 3, ["r0", "r1", "r2"], [1, None, 0])
    assert triples[0] == ("P", "42", "r1")
    assert triples[1] is None
    assert triples[2] == ("P", "42", "r0")
    assert all(t is None or t[1] != "successful rollout" for t in triples)
