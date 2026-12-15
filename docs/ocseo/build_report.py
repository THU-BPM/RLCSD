"""Build docs/ocseo/OCSEO_changes_report.pdf from report_template.md.

File:line references are resolved at build time from text anchors, so they stay
correct after edits. Usage (needs pandoc + xelatex; test deps on PYTHONPATH):

    PYTHONPATH=<deps>:third_party/verl:. python3 docs/ocseo/build_report.py
"""

from __future__ import annotations

import datetime
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "docs" / "ocseo"
BASE_COMMIT = "0f66611"  # design + plan commit; implementation starts after it


def line_of(path: str, needle: str) -> str:
    for i, line in enumerate((ROOT / path).read_text().splitlines(), 1):
        if needle in line:
            return f"`{path}:{i}`"
    raise SystemExit(f"anchor not found: {path} :: {needle!r}")


def L(spec: str) -> str:
    path, needle = spec.split(":", 1)
    return line_of(path, needle)


def short(anchor: str) -> str:
    """`a/b/c.py:12` -> `c.py:12` (full paths are in the files table)."""
    return "`" + anchor.strip("`").rsplit("/", 1)[-1] + "`"


def _tt(body: str) -> str:
    esc = body.replace("\\", "\\textbackslash{}").replace("_", "\\_\\allowbreak{}").replace("/", "/\\allowbreak{}")
    esc = esc.replace(":", ":\\allowbreak{}").replace("#", "\\#").replace("%", "\\%").replace("&", "\\&")
    return "\\texttt{" + esc + "}"


def breakable(line: str) -> str:
    """PDF only: let long identifiers in table cells wrap at _ / : boundaries."""
    line = re.sub(r"`([^`]+)`", lambda m: _tt(m.group(1)), line)
    return re.sub(r"(?<![\\\w{])(\w+(?:_\w+){2,})", lambda m: m.group(1).replace("_", "\\_\\allowbreak{}"), line)


# (proposal section, what it says, code anchor(s), tests)
MAPPING = [
    ("§2 notation", "p_t = π_old(·|h_t); q̂⁺_t proxy from a success-conditioned prompt; binary R",
     ["src/ocseo/core.py:def token_scores", "third_party/verl/verl/workers/actor/dp_actor.py:def _ocseo_prepare"],
     "test_ocseo_da_update_runs_and_logs (parity)"),
    ("§2 P0 mask", "I_t = 1[q̂⁺(y_t) > trajectory mean]", ["src/ocseo/core.py:def mean_mask"], "test_mean_mask_rule"),
    ("§2 R(I), ⟨·⟩₊", "⟨[αI − β(1−I)]H⟩₊ over successful tokens", ["src/ocseo/core.py:def aux_weights",
     "src/ocseo/actor.py:def aux_denominator"], "test_aux_weights_table, test_all_fail_zero_aux"),
    ("§3 detach", "masks, directions, teacher scores detached", ["src/ocseo/core.py:@torch.no_grad()",
     "src/ocseo/core.py:return (weights.detach()"], "test_scores_no_grad, test_weights_are_detached_in_loss"),
    ("§5 proposition", "e = −p⊙(log p + H), C = ⟨q⁺ − p, e⟩, ⟨∇V, e⟩ = V·C",
     ["src/ocseo/core.py:\"alignment\": ((q - p) * e)"], "test_alignment_identity"),
    ("§5.1 example", "p=(.7,.3), Q=(.2,.9) → C ≈ .1276; swap → C < 0", ["src/ocseo/core.py:def token_scores"],
     "test_worked_example"),
    ("§6 direction", "d = tanh(Ĉ/τ) frozen; hard sign; dead zone", ["src/ocseo/core.py:def direction",
     "src/ocseo/actor.py:if settings.tau_mode == \"batch_median\""], "test_direction_modes, test_batch_median_tau"),
    ("RQ1 (§1)", "does C give the correct direction? (falsification)", ["src/ocseo/core.py:def control_direction"],
     "test_control_direction_flip_and_shuffle"),
    ("§6 loss", "minimise L_RL − λ⟨I d H⟩₊ with current entropy",
     ["third_party/verl/verl/workers/actor/dp_actor.py:ocseo_aux = aux_loss_sum",
      "third_party/verl/verl/trainer/ppo/core_algos.py:def compute_policy_loss_ocseo"],
     "test_entropy_gradient_direction, test_positive_strength_changes_update"),
    ("§6 abstain", "no usable score → no auxiliary", ["src/ocseo/core.py:def score_valid_mask",
     "src/ocseo/contexts.py:def assign_sibling_sources"], "test_single_success_abstains_keeps_all, test_nonfinite_scores_abstain"),
    ("§6 logging", "selected fraction, aux loss, cost", ["src/ocseo/actor.py:def ocseo_metrics"], "test_metrics_keys"),
    ("§7 arms", "P0, random, KL, global, DA everywhere, DA masked, variants",
     ["scripts/make_ocseo_configs.py:ARMS = {"], "test_primary_suite, test_secondary_suite"),
    ("§8 protocol", "G=8, identical settings across arms, 3 paired seeds",
     ["scripts/make_ocseo_configs.py:_COMMON = {", "scripts/_run_verl.sh:SEED_ARGS="], "test_arms_share_base_settings"),
    ("Supp. §3.1", "alignment from frozen ordinary + positive distributions", ["third_party/verl/verl/workers/actor/dp_actor.py:sc = token_scores("], "test_chunked_equals_dense"),
    ("Supp. §3.2", "config switch; store scalars not logits; RLSD modulation off",
     ["third_party/verl/verl/workers/config/actor.py:ocseo_score:", "third_party/verl/verl/workers/actor/dp_actor.py:data.batch[\"ocseo_weight\"]"],
     "test_settings_validation"),
    ("Supp. §3.3", "α=β=0 equivalence, all-fail, padding, detach, gradient direction", ["tests/ocseo/test_core.py:def test_zero_strength_is_noop"],
     "test_zero_strength_reproduces_baseline_update, test_padding_invariance"),
    ("Supp. §4 D", "global numerator/denominator under DDP", ["third_party/verl/verl/workers/actor/dp_actor.py:ocseo_den = aux_denominator"],
     "test_aux_denominator_single_process"),
    ("Supp. §6 CPU gates", "shape, detach, finite grads, no-op for unavailable data", ["tests/ocseo/test_core.py:def test_finite_grad_extreme_logits"],
     "all of tests/ocseo"),
]

FILE_NOTES = {
    "src/ocseo/core.py": "**new** framework-neutral kernels: scores, masks, direction, weights, loss numerator",
    "src/ocseo/actor.py": "**new** settings, frozen targets, global denominator, metrics (no veRL imports)",
    "src/ocseo/contexts.py": "**new** keep-all sibling assignment, context mode",
    "src/ocseo/__init__.py": "**new** package",
    "src/self_distill_main.py": "`ocseo` in distill modes; q̂⁺ context routing; keep-all sibling builder; `math500` source",
    "third_party/verl/verl/workers/actor/dp_actor.py": "teacher mode for ocseo; scoring pass `_ocseo_prepare`; global denominator; auxiliary added to loss",
    "third_party/verl/verl/trainer/ppo/core_algos.py": "`ocseo` registered as the vanilla GRPO surrogate",
    "third_party/verl/verl/workers/config/actor.py": "`ocseo_*` policy-loss fields",
    "third_party/verl/verl/utils/dataset/rl_dataset.py": "`math500` uses the repo prompt",
    "scripts/_run_verl.sh": "accepts `ocseo`; forwards `ocseo_*`; `seed`; DP size from `n_gpus_per_node`",
    "scripts/make_ocseo_configs.py": "**new** generates all arm configs + run scripts",
    "scripts/prepare_ocseo_data.py": "**new** MATH-500 eval sets, DAPO-Math-17k train set",
    "configs/math_deepmath_ocseo/*.yaml": "**new** 14 primary-suite arm configs (13 ocseo arms + RLCSD; generated)",
    "configs/math_deepmath_ocseo_screen/*.yaml": "**new** 36 one-seed λ-screen configs (generated)",
    "configs/math_dapo/*.yaml": "**new** 13 secondary-suite arm configs (generated)",
    "scripts/math_deepmath_ocseo*/, scripts/math_dapo/": "**new** run scripts (generated)",
    "tests/ocseo/*.py": "**new** CPU test suite",
    "docs/superpowers/specs, docs/superpowers/plans": "design doc and implementation plan",
    "docs/ocseo/": "this report and its generator",
}


def run_tests() -> tuple[str, int]:
    out = subprocess.run([sys.executable, "-m", "pytest", "tests/ocseo", "-q", "-p", "no:warnings"],
                         cwd=ROOT, capture_output=True, text=True)
    last = [l for l in out.stdout.strip().splitlines() if l.strip()][-1]
    if out.returncode != 0:
        raise SystemExit(f"tests failed, not building report:\n{out.stdout[-3000:]}")
    n = int(re.search(r"(\d+) passed", last).group(1))
    return last.strip(), n


def main() -> int:
    import torch

    test_result, ntests = run_tests()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    text = (HERE / "report_template.md").read_text()
    rows = []
    for sec, what, anchors, tests in MAPPING:
        where = "; ".join(short(L(a)) for a in anchors)
        rows.append(f"| {sec} | {what.replace('|', chr(92) + '|')} | {where} | {tests} |")
    text = text.replace("{{MAPPING}}", "\n".join(rows))
    text = text.replace("{{FILES}}", "\n".join(f"| `{f}` | {n} |" for f, n in FILE_NOTES.items()))
    text = re.sub(r"\{\{L:([^}]+)\}\}", lambda m: L(m.group(1)), text)
    review = (HERE / "review_findings.md").read_text() if (HERE / "review_findings.md").exists() else "_pending_"
    rulings = (HERE / "rulings.md").read_text() if (HERE / "rulings.md").exists() else "_none_"
    for key, val in {
        "{{DATE}}": datetime.date.today().isoformat(), "{{COMMIT}}": commit, "{{NTESTS}}": str(ntests),
        "{{TESTRESULT}}": test_result, "{{TORCH}}": torch.__version__.split("+")[0],
        "{{REVIEW}}": review, "{{RULINGS}}": rulings,
    }.items():
        text = text.replace(key, val)
    md = HERE / "OCSEO_changes_report.md"
    md.write_text(text)
    tex_md = HERE / ".OCSEO_changes_report.pdf.md"
    tex_md.write_text("\n".join(breakable(l) if l.startswith("|") else l for l in text.splitlines()) + "\n")
    pdf = HERE / "OCSEO_changes_report.pdf"
    subprocess.run(["pandoc", str(tex_md), "-f", "markdown", "-o", str(pdf), "--pdf-engine=xelatex",
                    "-V", "geometry:margin=2cm", "-V", "fontsize=10pt",
                    "-V", "mainfont=DejaVu Serif", "-V", "monofont=DejaVu Sans Mono",
                    "-V", "sansfont=DejaVu Sans", "-V", "mathfont=DejaVu Math TeX Gyre"], check=True, cwd=HERE)
    tex_md.unlink()
    print(f"wrote {pdf} ({test_result})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
