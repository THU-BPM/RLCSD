"""Early-stop guard for the 1-GPU da_masked pilot run (pre-registered in the pilot plan).

Stops da_masked if, against the grpo run at the same steps (same seed -> same prompts):
  * entropy:  mean entropy over the last 10 matched steps > 2x grpo's, or
  * reward:   mean reward over the last 20 matched steps is more than 0.15 below grpo's.
Checks every 5 minutes; on a trigger it records the reason and sends SIGTERM to the da_masked
training driver (the queue then logs a non-zero exit and the prune watcher keeps all its
checkpoints). Exits when the da_masked run has ended.

Usage: python scripts/ocseo_early_stop_guard.py [--grpo-log ...] [--da-log ...]
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "outputs/math_deepmath_ocseo_1gpu_pilot/logs"
DA_EXPERIMENT = "trainer.experiment_name=qwen3_1_7b_da_masked"

ENTROPY_WINDOW, ENTROPY_FACTOR = 10, 2.0
REWARD_WINDOW, REWARD_GAP = 20, 0.15

_STEP = re.compile(r"step:(\d+) - (.*)")


def _metric(text: str, key: str):
    m = re.search(re.escape(key) + r":(?:np\.float64\()?([-\d.eE]+)", text)
    return float(m.group(1)) if m else None


def parse_steps(log_text: str) -> dict[int, dict[str, float]]:
    out = {}
    for m in _STEP.finditer(log_text):
        h, r = _metric(m.group(2), "actor/entropy"), _metric(m.group(2), "critic/score/mean")
        if h is not None and r is not None:
            out[int(m.group(1))] = {"entropy": h, "reward": r}
    return out


def decide(grpo: dict[int, dict], da: dict[int, dict]) -> str | None:
    steps = sorted(set(grpo) & set(da))
    if len(steps) >= ENTROPY_WINDOW:
        w = steps[-ENTROPY_WINDOW:]
        hd = sum(da[s]["entropy"] for s in w) / len(w)
        hg = sum(grpo[s]["entropy"] for s in w) / len(w)
        if hd > ENTROPY_FACTOR * hg:
            return (f"entropy over steps {w[0]}-{w[-1]}: da_masked {hd:.4f} > "
                    f"{ENTROPY_FACTOR:g} x grpo {hg:.4f}")
    if len(steps) >= REWARD_WINDOW:
        w = steps[-REWARD_WINDOW:]
        gap = sum(da[s]["reward"] - grpo[s]["reward"] for s in w) / len(w)
        if gap < -REWARD_GAP:
            return f"reward over steps {w[0]}-{w[-1]}: da_masked is {-gap:.3f} below grpo (limit {REWARD_GAP})"
    return None


def _driver_pids() -> list[int]:
    pids = []
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "src.self_distill_main" in cmd and DA_EXPERIMENT in cmd and "ocseo_early_stop_guard" not in cmd:
            pids.append(int(p.name))
    return pids


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grpo-log", type=Path, default=LOGS / "pilot_grpo.log")
    ap.add_argument("--da-log", type=Path, default=LOGS / "pilot_da_masked.log")
    ap.add_argument("--interval", type=int, default=300)
    a = ap.parse_args(argv)
    print(f"[guard] {time.strftime('%F %T')} watching {a.da_log.name} against {a.grpo_log.name}", flush=True)
    while not a.da_log.exists():
        time.sleep(a.interval)
    while True:
        da_text = a.da_log.read_text(errors="replace")
        reason = decide(parse_steps(a.grpo_log.read_text(errors="replace")), parse_steps(da_text))
        if reason:
            pids = _driver_pids()
            print(f"[guard] {time.strftime('%F %T')} EARLY STOP: {reason}; SIGTERM -> {pids}", flush=True)
            for pid in pids:
                os.kill(pid, signal.SIGTERM)
            return 0
        if "=== pilot_da_masked exit" in da_text:
            print(f"[guard] {time.strftime('%F %T')} da_masked ended without an early stop", flush=True)
            return 0
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
