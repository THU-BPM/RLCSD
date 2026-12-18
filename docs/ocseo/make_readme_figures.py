"""Figures for the README (static PNGs, light background).

  assets/ocseo/worked_example.png   proposal §5.1: when the success context points toward
                                    higher vs lower entropy (values from src/ocseo/core.py)
  assets/ocseo/smoke_abs_c.png      measured |C| quantiles per step, 1-GPU smoke run
                                    (outputs/.../smoke_da_masked.log), motivating tau = p90|C|

Usage: python docs/ocseo/make_readme_figures.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.ocseo.core import token_scores  # noqa: E402

OUT = ROOT / "assets" / "ocseo"
SMOKE_LOG = ROOT / "outputs/math_deepmath_ocseo_1gpu_smoke/logs/smoke_da_masked.log"

# Validated default categorical slots 1-2 (light surface) + text inks.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def _case(Q):
    p = torch.tensor([0.7, 0.3], dtype=torch.float64)
    Q = torch.tensor(Q, dtype=torch.float64)
    q = p * Q / (p * Q).sum()
    c = token_scores(p.log().view(1, 1, -1), q.log().view(1, 1, -1), torch.zeros(1, 1, dtype=torch.long))
    H = lambda x: float(-(x * x.log()).sum())  # noqa: E731
    return p.tolist(), q.tolist(), float(c["alignment"]), H(p), H(q)


def worked_example():
    cases = [([0.2, 0.9], "Success depends on the less likely action"),
             ([0.9, 0.2], "Success depends on the likely action")]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True)
    for ax, (Q, title) in zip(axes, cases):
        p, q, C, Hp, Hq = _case(Q)
        xs = [0, 1]
        w = 0.36
        ax.bar([x - w / 2 - 0.01 for x in xs], p, w, color=BLUE, label="p  (ordinary prompt)", zorder=3)
        ax.bar([x + w / 2 + 0.01 for x in xs], q, w, color=ORANGE, label="q̂⁺  (success context)", zorder=3)
        for x, a, b in zip(xs, p, q):
            ax.text(x - w / 2 - 0.01, a + 0.02, f"{a:.2f}", ha="center", fontsize=9, color=INK2)
            ax.text(x + w / 2 + 0.01, b + 0.02, f"{b:.2f}", ha="center", fontsize=9, color=INK2)
        ax.set_xticks(xs, [f"action a₁\nQ = {Q[0]}", f"action a₂\nQ = {Q[1]}"])
        ax.set_ylim(0, 1.5)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.set_title(title, fontsize=10, color=INK2, loc="left")
        verdict = "raise entropy  (d > 0)" if C > 0 else "lower entropy  (d < 0)"
        ax.text(0.98, 0.97, f"C = {C:+.4f}\nH(p) = {Hp:.3f} → H(q̂⁺) = {Hq:.3f}\n⇒ {verdict}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID))
    axes[0].set_ylabel("probability")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Proposal §5.1 worked example: the sign of C says which way entropy should move",
                 x=0.01, y=1.03, ha="left", fontsize=11, color=INK)
    fig.savefig(OUT / "worked_example.png")
    plt.close(fig)


def smoke_abs_c():
    rows = []
    for line in re.findall(r"step:\d+ - .*", SMOKE_LOG.read_text()):
        d = dict(re.findall(r"([\w/]+):(?:np\.float64\()?([-\d.e]+)", line))
        rows.append((int(line.split()[0].split(":")[1]), float(d["ocseo/abs_alignment_p50"]),
                     float(d["ocseo/abs_alignment_p90"])))
    steps, p50, p90 = zip(*rows)
    fig, ax = plt.subplots(figsize=(8.6, 3.3))
    ax.plot(steps, p90, color=ORANGE, lw=2, marker="o", ms=4, zorder=3)
    ax.plot(steps, p50, color=BLUE, lw=2, marker="o", ms=4, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(5e-9, 0.5)
    ax.set_xlim(0.5, max(steps) + 4.2)
    ax.set_xticks(range(1, max(steps) + 1, 2))
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel("training step (1-GPU smoke run, Qwen3-1.7B, DeepMath L5–7)")
    ax.set_ylabel("|C| over successful tokens")
    ax.text(max(steps) + 0.4, p90[-1], "90th percentile\n(stable → used as τ)", va="center", fontsize=9, color=INK)
    ax.text(max(steps) + 0.4, p50[-1], "median\n(unstable)", va="center", fontsize=9, color=INK)
    ax.set_title("C is heavy-tailed: most tokens carry no directional signal, a few carry a lot",
                 loc="left", fontsize=11, color=INK)
    fig.savefig(OUT / "smoke_abs_c.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    worked_example()
    smoke_abs_c()
    print("wrote", *(p.name for p in sorted(OUT.glob("*.png"))))
