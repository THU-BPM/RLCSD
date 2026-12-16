"""Arm configs: identical base settings, exact arm table (design §5.4 + RL-expert setup)."""

import importlib.util
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("make_ocseo_configs", ROOT / "scripts" / "make_ocseo_configs.py")
gen = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gen)

ARM_KEYS = {"method", "output_dir", "experiment_name", "teacher_mode", "kl_loss_coef", "correct_privileged_hint_source"}

EXPECTED_ARMS = {
    # arm: (score, actuator, direction, teacher, lambda>0)
    "grpo": ("none", "global", "soft", "rollout", False),
    "global_entropy": ("none", "global", "soft", "rollout", True),
    "p0": ("p0", "plain", "soft", "rollout", True),
    "random": ("random", "plain", "soft", "rollout", True),
    "kl": ("kl", "plain", "soft", "rollout", True),
    "da_all": ("none", "da", "soft", "rollout", True),
    "da_masked": ("p0", "da", "soft", "rollout", True),
    "da_masked_hard": ("p0", "da", "hard", "rollout", True),
    "da_masked_deadzone": ("p0", "da", "deadzone", "rollout", True),
    "da_masked_fixed_teacher": ("p0", "da", "soft", "fixed", True),
    "da_hybrid": ("p0", "da_hybrid", "soft", "rollout", True),
    "da_masked_flip": ("p0", "da", "soft", "rollout", True),
    "da_masked_signshuffle": ("p0", "da", "soft", "rollout", True),
}
CONTROLS = {"da_masked_flip": "flip", "da_masked_signshuffle": "shuffle"}


def _load(dirname):
    return {p.stem: yaml.safe_load(p.read_text()) for p in sorted((ROOT / "configs" / dirname).glob("*.yaml"))}


def _strength(c):
    return max(c.get("ocseo_lambda", 0), c.get("ocseo_alpha", 0), c.get("ocseo_beta", 0)) > 0


def _check_suite(dirname, prefix, extra_arms=()):
    cfgs = _load(dirname)
    assert set(cfgs) == {f"{prefix}_{a}" for a in list(EXPECTED_ARMS) + list(extra_arms)}
    for arm, (score, act, direc, teacher, strong) in EXPECTED_ARMS.items():
        c = cfgs[f"{prefix}_{arm}"]
        assert c["method"] == "ocseo"
        assert (c["ocseo_score"], c["ocseo_actuator"], c["ocseo_direction"], c["ocseo_teacher"]) == (
            score, act, direc, teacher), arm
        assert _strength(c) == strong, arm
        assert c.get("ocseo_direction_control", "none") == CONTROLS.get(arm, "none"), arm
        if act in ("da", "da_hybrid"):
            assert c["ocseo_tau_mode"] == "batch_p90", arm
    base = None
    for name, c in cfgs.items():
        b = {k: v for k, v in c.items() if k not in ARM_KEYS and not k.startswith(("ocseo_", "rlcsd_"))}
        if base is None:
            base = b
        assert b == base, name
    return cfgs


def test_primary_suite():
    cfgs = _check_suite("math_deepmath_ocseo", "qwen3_1_7b", extra_arms=("rlcsd",))
    c = cfgs["qwen3_1_7b_da_masked"]
    assert c["model_path"] == "Qwen/Qwen3-1.7B"
    assert c["train_dataset"] == "deepmath_filtered_level5_7"
    assert c["val_dataset"] == "amc23,aime24,aime25,math500"
    assert c["privileged_text_source"] == "gt_cot"
    assert (c["max_prompt_length"], c["max_completion_length"], c["val_max_completion_length"]) == (2048, 8192, 38912)
    assert c["student_enable_thinking"] is True and c["teacher_enable_thinking"] is True
    assert (c["group_size"], c["per_device_batch_size"], c["ppo_mini_batch_size"]) == (8, 8, 16)
    assert c["learning_rate"] == 1e-6 and c["kl_loss_coef"] == 0.001
    assert c["use_legacy_worker_impl"] == "enable"
    # untruncated training sampling so full-vocab entropy/C match the behaviour policy
    assert (c["top_p"], c["top_k_sampling"]) == (1.0, -1)
    assert (c["val_top_p"], c["val_top_k"]) == (0.95, 20)
    assert cfgs["qwen3_1_7b_rlcsd"]["method"] == "rlcsd"


def test_secondary_suite():
    cfgs = _check_suite("math_dapo", "qwen2_5_math_1_5b")
    c = cfgs["qwen2_5_math_1_5b_da_masked"]
    assert c["model_path"] == "Qwen/Qwen2.5-Math-1.5B"
    assert c["train_dataset"] == "dapo_math_17k"
    assert c["val_dataset"] == "math500,aime24,aime25"
    assert c["privileged_text_source"] == "self_rollout"
    assert (c["max_prompt_length"], c["max_completion_length"], c["val_max_completion_length"]) == (1024, 2048, 2048)
    assert c["actor_max_token_len_per_gpu"] == 4096
    assert c["student_enable_thinking"] is False


def test_committed_configs_match_generator():
    for suite, files in gen.build_all().items():
        for name, cfg in files.items():
            on_disk = yaml.safe_load((ROOT / "configs" / suite / f"{name}.yaml").read_text())
            assert on_disk == cfg, f"{suite}/{name}.yaml is stale; rerun scripts/make_ocseo_configs.py"


def test_run_scripts_exist():
    for suite, files in gen.build_all().items():
        for name in files:
            script = ROOT / "scripts" / suite / f"run_{name}.sh"
            assert script.exists(), script
            assert f"configs/{suite}/{name}.yaml" in script.read_text()


def test_launcher_accepts_ocseo():
    text = (ROOT / "scripts" / "_run_verl.sh").read_text()
    assert "|ocseo)" in text or "|ocseo|" in text
    for key in ("ocseo_score", "ocseo_actuator", "ocseo_lambda", "ocseo_tau", "ocseo_teacher"):
        assert key in text
    assert "NUM_DP=$((N_GPUS_PER_NODE / TP))" in text


def test_lambda_screen_suite():
    cfgs = _load("math_deepmath_ocseo_screen")
    strong = [a for a, v in EXPECTED_ARMS.items() if v[4]]
    expected = {f"qwen3_1_7b_{a}_lam{tag}" for a in strong for tag in ("1e-3", "3e-3", "1e-2")}
    assert set(cfgs) == expected
    c = cfgs["qwen3_1_7b_p0_lam3e-3"]
    assert c["ocseo_lambda"] == c["ocseo_alpha"] == c["ocseo_beta"] == 0.003
    assert c["max_completion_length"] == 8192


def test_one_gpu_smoke_suite():
    """GPU 0 only: grpo gate vs da_masked, primary setup with 1-GPU batch/logging/eval changes."""
    cfgs = _load("math_deepmath_ocseo_1gpu_smoke")
    assert set(cfgs) == {"qwen3_1_7b_grpo", "qwen3_1_7b_da_masked"}
    primary = _load("math_deepmath_ocseo")
    changed = {"n_gpus_per_node": 1, "ppo_mini_batch_size": 8, "use_swanlab": False,
               "val_before_train": False, "eval_steps": -1, "save_steps": -1}
    for name, c in cfgs.items():
        for k, v in changed.items():
            assert c[k] == v, (name, k)
        ref = primary[name]
        same = {k for k in ref if k not in changed and k not in ("output_dir", "project_name")}
        assert {k: c[k] for k in same} == {k: ref[k] for k in same}, name
        assert "1gpu_smoke" in c["output_dir"]
    script = (ROOT / "scripts" / "math_deepmath_ocseo_1gpu_smoke" / "run_qwen3_1_7b_da_masked.sh").read_text()
    assert 'CUDA_VISIBLE_DEVICES:-0}' in script


def test_one_gpu_calibration_suite():
    """lambda calibration: da_masked at 0.03 / 0.1, same data order as the grpo smoke run."""
    cfgs = _load("math_deepmath_ocseo_1gpu_calib")
    smoke = _load("math_deepmath_ocseo_1gpu_smoke")["qwen3_1_7b_grpo"]
    assert set(cfgs) == {"qwen3_1_7b_da_masked_lam3e-2", "qwen3_1_7b_da_masked_lam1e-1"}
    for name, lam in (("qwen3_1_7b_da_masked_lam3e-2", 0.03), ("qwen3_1_7b_da_masked_lam1e-1", 0.1)):
        c = cfgs[name]
        assert c["ocseo_lambda"] == c["ocseo_alpha"] == c["ocseo_beta"] == lam
        assert (c["ocseo_score"], c["ocseo_actuator"], c["ocseo_tau_mode"]) == ("p0", "da", "batch_p90")
        for k in ("seed", "n_gpus_per_node", "ppo_mini_batch_size", "per_device_batch_size", "max_completion_length"):
            assert c[k] == smoke[k], (name, k)
        assert c.get("shuffle", False) is False  # same prompt order as the grpo smoke reference
        assert c["eval_steps"] == -1 and c["save_steps"] == -1
    script = (ROOT / "scripts" / "math_deepmath_ocseo_1gpu_calib" / "run_qwen3_1_7b_da_masked_lam1e-1.sh").read_text()
    assert "trainer.total_training_steps=20" in script and "CUDA_VISIBLE_DEVICES:-0}" in script


def test_one_gpu_pilot_suite():
    """200-step single-seed pilot: grpo (scored, zero strength) vs da_masked; eval + ckpt every 50."""
    cfgs = _load("math_deepmath_ocseo_1gpu_pilot")
    g = cfgs["qwen3_1_7b_grpo"]
    # The baseline runs the scoring pass at zero strength, so both arms log |C| and the entropy split.
    assert (g["ocseo_score"], g["ocseo_actuator"], g["ocseo_tau_mode"]) == ("p0", "da", "batch_p90")
    assert g["ocseo_lambda"] == g["ocseo_alpha"] == g["ocseo_beta"] == 0.0
    assert g["val_before_train"] is True  # base-model score, measured once
    for c in cfgs.values():
        assert c["n_gpus_per_node"] == 1 and c["ppo_mini_batch_size"] == 8 and c["use_swanlab"] is False
        assert c["shuffle"] is True and c["seed"] == 1
        assert c["eval_steps"] == 50 and c["save_steps"] == 50 and c["val_n"] == 12
        assert c["val_dataset"] == "amc23,aime24,aime25"
        assert c["val_batch_size"] == 143  # all 143 eval problems in one vLLM batch (9 batches took ~6.8 h)
        assert "1gpu_pilot" in c["output_dir"]
    assert gen.PILOT_LAMBDA == 0.3  # chosen after the 20-step calibration (0.03 / 0.1 showed no effect)
    if gen.PILOT_LAMBDA is None:
        assert set(cfgs) == {"qwen3_1_7b_grpo"}
    else:
        d = cfgs["qwen3_1_7b_da_masked"]
        assert d["ocseo_lambda"] == d["ocseo_alpha"] == d["ocseo_beta"] == gen.PILOT_LAMBDA
        assert d["val_before_train"] is False
        base = {k: v for k, v in g.items() if not k.startswith("ocseo_") and k not in ARM_KEYS | {"val_before_train"}}
        assert base == {k: v for k, v in d.items() if not k.startswith("ocseo_") and k not in ARM_KEYS | {"val_before_train"}}
    script = (ROOT / "scripts" / "math_deepmath_ocseo_1gpu_pilot" / "run_qwen3_1_7b_grpo.sh").read_text()
    assert "trainer.total_training_steps=200" in script and "CUDA_VISIBLE_DEVICES:-0}" in script
