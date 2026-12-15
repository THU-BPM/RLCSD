"""Success-context selection for DA-OCSEO's q+ proxy (driver side).

Two sources (design §5.1 step 3):
  gt_cot       : the dataset's ground-truth reasoning + answer (primary pilot,
                 DeepMath). Uses the repo's existing GT teacher path.
  self_rollout : a verified successful sibling rollout of the same prompt,
                 never the rollout itself (DAPO secondary setup).
Rollouts are never filtered out: a rollout without a usable context keeps its
place and its GRPO loss, and only abstains from the auxiliary.
"""

from __future__ import annotations

import random


def context_mode(actuator: str, privileged_text_source: str) -> str:
    """'none' when no success context is needed (global entropy arm)."""
    if actuator == "global":
        return "none"
    return privileged_text_source


def assign_sibling_sources(uids, rewards, rng: random.Random) -> list[int | None]:
    """For each rollout, a random verified-successful sibling index != self, else None."""
    groups: dict[str, list[int]] = {}
    for idx, uid in enumerate(uids):
        groups.setdefault(str(uid), []).append(idx)
    out: list[int | None] = [None] * len(uids)
    for members in groups.values():
        positives = [i for i in members if rewards[i] > 0]
        for i in members:
            pool = [j for j in positives if j != i]
            if pool:
                out[i] = rng.choice(pool)
    return out


def teacher_truncated(prompt_token_lens, response_token_lens, budget: int) -> list[bool]:
    """True where the teacher prompt does not fit in ``budget - response length``.

    The repo's teacher packer keeps the prompt TAIL when it overflows, which drops
    the chat header and problem statement; such rollouts must abstain.
    """
    return [p > max(int(budget) - r, 0) for p, r in zip(prompt_token_lens, response_token_lens)]


def sibling_context_triples(problems, answers, responses_text, sources):
    """(problem, GT answer, sibling solution text) per rollout, or None when abstaining.

    The answer is the problem's real ground truth: a correct sibling reached it.
    """
    return [None if s is None else (problems[s], answers[s], responses_text[s]) for s in sources]
