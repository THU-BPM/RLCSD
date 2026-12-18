"""Keep only the best-evaluated checkpoint of a finished veRL run; delete the others.

"Best" = highest pooled mean@N over the validation sets, i.e. each dataset's mean@N weighted by
its number of problems (= the per-problem mean over all of them), read from the run log's
`val-core/<source>/<acc|reward>/mean@N` metrics. Ties go to the later step.

Safety: refuses (deletes nothing) unless the log ends the run with "=== <name> exit 0 ===",
and unless every checkpoint on disk has a score. Only `global_step_<N>` folders inside the run's
`trainer.default_local_dir` are removed. The decision is saved to pruned_checkpoints.json there.
Evaluation results stay in the log, so every step's score remains available after pruning.

Usage: python scripts/prune_checkpoints.py --log <run.log> --name <run name> [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VAL_PARQUET = ROOT / "data/verl/amc23+aime24+aime25/val.parquet"

_STEP = re.compile(r"step:(\d+) - (.*)")
_VAL = re.compile(r"val-core/([^/\s]+)/(?:acc|reward)/mean@\d+:(?:np\.float64\()?([-\d.eE]+)")


class PruneRefused(RuntimeError):
    pass


def parse_val_scores(log_text: str) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    for m in _STEP.finditer(log_text):
        vals = {src: float(v) for src, v in _VAL.findall(m.group(2))}
        if vals:
            out[int(m.group(1))] = vals
    return out


def pooled(scores: dict[str, float], counts: dict[str, int]) -> float:
    total = sum(counts.values())
    return sum(scores[src] * n for src, n in counts.items()) / total  # KeyError if a source is missing


def choose_best(pooled_by_step: dict[int, float]) -> int:
    return max(pooled_by_step, key=lambda s: (pooled_by_step[s], s))


def run_dir_from_log(log_text: str, root: Path = ROOT) -> Path:
    m = re.search(r"trainer\.default_local_dir=(\S+)", log_text)
    if not m:
        raise PruneRefused("no trainer.default_local_dir in the log")
    p = Path(m.group(1))
    return p if p.is_absolute() else (root / p).resolve()


def val_counts(path: Path = VAL_PARQUET) -> dict[str, int]:
    import pandas as pd

    return {str(k): int(v) for k, v in pd.read_parquet(path, columns=["data_source"])["data_source"].value_counts().items()}


def prune_run(log_text: str, name: str, counts: dict[str, int], run_dir: Path | None = None,
              dry_run: bool = False) -> dict:
    if f"=== {name} exit 0 ===" not in log_text:
        raise PruneRefused(f"{name} has not finished successfully; keeping all checkpoints")
    run_dir = run_dir or run_dir_from_log(log_text)
    ckpts = {int(p.name.split("_")[-1]): p for p in run_dir.glob("global_step_*")
             if p.is_dir() and re.fullmatch(r"global_step_\d+", p.name)}
    if not ckpts:
        raise PruneRefused(f"no checkpoints in {run_dir}")
    scores = parse_val_scores(log_text)
    missing = sorted(set(ckpts) - set(scores))
    if missing:
        raise PruneRefused(f"checkpoints without an evaluation score: {missing}; keeping all")
    by_step = {s: pooled(scores[s], counts) for s in ckpts}
    best = choose_best(by_step)
    record = {"run": name, "run_dir": str(run_dir), "pooled_mean_by_step": {str(s): by_step[s] for s in sorted(by_step)},
              "kept_step": best, "deleted_steps": sorted(s for s in ckpts if s != best), "counts": counts}
    if dry_run:
        return record
    for s in record["deleted_steps"]:
        shutil.rmtree(ckpts[s])
    (run_dir / "latest_checkpointed_iteration.txt").write_text(str(best))
    (run_dir / "pruned_checkpoints.json").write_text(json.dumps(record, indent=2))
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        rec = prune_run(a.log.read_text(errors="replace"), a.name, val_counts(), dry_run=a.dry_run)
    except PruneRefused as e:
        print(f"[prune] {a.name}: refused: {e}")
        return 1
    print(f"[prune] {a.name}: kept global_step_{rec['kept_step']} "
          f"(pooled mean {rec['pooled_mean_by_step'][str(rec['kept_step'])]:.4f}); "
          f"{'would delete' if a.dry_run else 'deleted'} {rec['deleted_steps']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
