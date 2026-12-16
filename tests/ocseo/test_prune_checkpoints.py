"""Checkpoint pruning: keep the best-evaluated checkpoint of a finished run, delete the rest."""

import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("prune_checkpoints", ROOT / "scripts" / "prune_checkpoints.py")
pc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pc)

COUNTS = {"amc23": 83, "aime24": 30, "aime25": 30}


def _step_line(step, amc, a24, a25):
    return (f"(SelfDistillTaskRunner pid=1) step:{step} - actor/entropy:0.3 - "
            f"val-core/amc23/acc/mean@12:{amc} - val-core/amc23/acc/pass@12:0.9 - "
            f"val-core/aime24/acc/mean@12:np.float64({a24}) - val-core/aime25/acc/mean@12:{a25} - "
            f"critic/score/mean:0.5\n")


LOG = ("trainer.default_local_dir=./outputs/x/grpo/20261215.181447 trainer.n_gpus_per_node=1\n"
       + "(SelfDistillTaskRunner pid=1) step:49 - actor/entropy:0.3 - critic/score/mean:0.5\n"
       + _step_line(50, 0.40, 0.10, 0.10)
       + _step_line(100, 0.50, 0.20, 0.10)
       + _step_line(150, 0.45, 0.20, 0.20)
       + _step_line(200, 0.42, 0.10, 0.15)
       + "=== pilot_grpo exit 0 ===\n")


def test_parse_val_scores_reads_mean_at_n_per_source():
    s = pc.parse_val_scores(LOG)
    assert sorted(s) == [50, 100, 150, 200]
    assert s[100] == {"amc23": 0.50, "aime24": 0.20, "aime25": 0.10}


def test_pooled_is_the_per_problem_mean():
    # weights = problem counts -> mean over all 143 problems
    assert pc.pooled({"amc23": 0.5, "aime24": 0.2, "aime25": 0.1}, COUNTS) == pytest.approx(
        (83 * 0.5 + 30 * 0.2 + 30 * 0.1) / 143)
    with pytest.raises(KeyError):
        pc.pooled({"amc23": 0.5}, COUNTS)  # a missing source never silently counts as 0


def test_choose_best_prefers_later_step_on_ties():
    assert pc.choose_best({50: 0.3, 100: 0.4, 150: 0.4, 200: 0.35}) == 150


def test_run_dir_from_log():
    assert pc.run_dir_from_log(LOG, ROOT) == ROOT / "outputs/x/grpo/20261215.181447"


def _make_run(tmp_path, steps):
    run = tmp_path / "run"
    for s in steps:
        (run / f"global_step_{s}" / "actor").mkdir(parents=True)
        (run / f"global_step_{s}" / "actor" / "model.pt").write_text("w")
    (run / "latest_checkpointed_iteration.txt").write_text(str(max(steps)))
    (run / "other_file.txt").write_text("keep me")
    return run


def test_prune_keeps_best_and_records(tmp_path):
    run = _make_run(tmp_path, [50, 100, 150, 200])
    rec = pc.prune_run(LOG, "pilot_grpo", COUNTS, run_dir=run)
    best = pc.choose_best({k: pc.pooled(v, COUNTS) for k, v in pc.parse_val_scores(LOG).items()})
    assert best == 100  # (83*.50 + 30*.20 + 30*.10)/143 = .353 beats step 150 (.345)
    assert sorted(p.name for p in run.glob("global_step_*")) == ["global_step_100"]
    assert (run / "other_file.txt").exists()
    assert (run / "latest_checkpointed_iteration.txt").read_text() == "100"
    saved = json.loads((run / "pruned_checkpoints.json").read_text())
    assert saved == rec and rec["kept_step"] == 100 and sorted(rec["deleted_steps"]) == [50, 150, 200]


def test_prune_refuses_unfinished_run(tmp_path):
    run = _make_run(tmp_path, [50, 100])
    with pytest.raises(pc.PruneRefused):
        pc.prune_run(LOG.replace("=== pilot_grpo exit 0 ===\n", ""), "pilot_grpo", COUNTS, run_dir=run)
    with pytest.raises(pc.PruneRefused):
        pc.prune_run(LOG.replace("exit 0", "exit 1"), "pilot_grpo", COUNTS, run_dir=run)
    assert len(list(run.glob("global_step_*"))) == 2


def test_prune_refuses_checkpoint_without_score(tmp_path):
    run = _make_run(tmp_path, [50, 100, 175])  # step 175 was never evaluated
    with pytest.raises(pc.PruneRefused):
        pc.prune_run(LOG, "pilot_grpo", COUNTS, run_dir=run)
    assert len(list(run.glob("global_step_*"))) == 3


def test_dry_run_deletes_nothing(tmp_path):
    run = _make_run(tmp_path, [50, 100, 150, 200])
    rec = pc.prune_run(LOG, "pilot_grpo", COUNTS, run_dir=run, dry_run=True)
    assert rec["kept_step"] == 100
    assert len(list(run.glob("global_step_*"))) == 4
    assert not (run / "pruned_checkpoints.json").exists()
