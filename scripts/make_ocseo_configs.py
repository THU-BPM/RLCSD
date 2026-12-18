"""Generate the DA-OCSEO arm configs and run scripts.

Every arm in a suite shares one base dict; only `method`, `ocseo_*` keys and a few
method-specific keys differ (proposal §8: identical rollout temperature, max length,
group size, base GRPO implementation and optimizer across arms).

Suites
  math_deepmath_ocseo  primary pilot (RL-expert decision): Qwen3-1.7B, thinking on,
                       DeepMath level 5-7, GT CoT success context, 8192-token training
                       completions; eval AMC23/AIME24/AIME25 (+MATH-500) mean@12.
  math_dapo            secondary (proposal §8 protocol): Qwen2.5-Math-1.5B,
                       DAPO-Math-17k, verified-sibling success context, 2048 tokens.

Usage:  python scripts/make_ocseo_configs.py      (rewrites configs/ and scripts/ suites)
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# A100 indices on the target node (nvidia-smi: 0,2,3,4,5,7 are A100 80GB).
DEFAULT_GPUS = "0,2,3,4,5,7"

# Shared optimisation / sampling settings (RLCSD Table 7 values).
_COMMON = {
    "use_lora": False,
    "learning_rate": 1e-6,
    "num_epochs": 30,
    "per_device_batch_size": 8,
    "group_size": 8,
    "ppo_mini_batch_size": 16,
    "max_grad_norm": 1.0,
    "warmup_steps": 50,
    "weight_decay": 0.01,
    "max_train_samples": 60000,
    "save_steps": 50,
    "eval_steps": 50,
    "logging_steps": 5,
    "rollout_is": "token",
    "rollout_is_threshold": 2.0,
    "temperature": 1.0,
    # Untruncated training sampling: p_t, H_t and C_t are full-softmax quantities, so the
    # rollout law must be the full softmax too (RL-expert review). Eval keeps 0.95 / 20.
    "top_p": 1.0,
    "top_k_sampling": -1,
    "val_do_sample": True,
    "val_n": 12,
    "val_temperature": 0.6,
    "val_top_p": 0.95,
    "val_top_k": 20,
    "val_batch_size": 16,
    "privileged_text_mode": "solution_answer",
    "vllm_gpu_memory_utilization": 0.6,
    "vllm_tensor_parallel_size": 1,
    "n_gpus_per_node": 6,
    "use_legacy_worker_impl": "enable",
    "kl_loss_coef": 0.001,
    "epsilon": 0.2,
    "data_dir": "./data",
    "use_swanlab": True,
    "val_before_train": True,
    "seed": 1,
}

PRIMARY = {
    **_COMMON,
    "model_path": "Qwen/Qwen3-1.7B",
    "max_prompt_length": 2048,
    "max_completion_length": 8192,
    "val_max_completion_length": 38912,
    "actor_max_token_len_per_gpu": 40960,
    "student_enable_thinking": True,
    "val_enable_thinking": True,
    "teacher_enable_thinking": True,
    "privileged_text_source": "gt_cot",
    "train_dataset": "deepmath_filtered_level5_7",
    "val_dataset": "amc23,aime24,aime25,math500",
    "project_name": "ocseo-qwen3_1_7b-math_deepmath",
}

SECONDARY = {
    **_COMMON,
    "model_path": "Qwen/Qwen2.5-Math-1.5B",
    "max_prompt_length": 1024,
    "max_completion_length": 2048,
    "val_max_completion_length": 2048,
    # Also the teacher's total token budget: the model's 4096 context.
    "actor_max_token_len_per_gpu": 4096,
    "student_enable_thinking": False,
    "val_enable_thinking": False,
    "teacher_enable_thinking": False,
    "privileged_text_source": "self_rollout",
    "train_dataset": "dapo_math_17k",
    "val_dataset": "math500,aime24,aime25",
    "project_name": "ocseo-qwen2_5_math_1_5b-math_dapo",
}

# Defaults from the supplement kernel; tau / lambda are to be tuned (see design §5.3).
_STRENGTH = {"ocseo_lambda": 0.01, "ocseo_alpha": 0.01, "ocseo_beta": 0.01}
_KNOBS = {"ocseo_tau": 0.05, "ocseo_deadzone": 0.01, "ocseo_score_chunk": 256, "ocseo_score_micro_batch_size": 1}
_ZERO = {"ocseo_lambda": 0.0, "ocseo_alpha": 0.0, "ocseo_beta": 0.0}

# arm -> (score, actuator, direction, teacher, strength, direction control)
ARMS = {
    "grpo": ("none", "global", "soft", "rollout", _ZERO, "none"),  # zero-strength gate == GRPO baseline
    "global_entropy": ("none", "global", "soft", "rollout", _STRENGTH, "none"),
    "p0": ("p0", "plain", "soft", "rollout", _STRENGTH, "none"),
    "random": ("random", "plain", "soft", "rollout", _STRENGTH, "none"),
    "kl": ("kl", "plain", "soft", "rollout", _STRENGTH, "none"),
    "da_all": ("none", "da", "soft", "rollout", _STRENGTH, "none"),
    "da_masked": ("p0", "da", "soft", "rollout", _STRENGTH, "none"),
    "da_masked_hard": ("p0", "da", "hard", "rollout", _STRENGTH, "none"),
    "da_masked_deadzone": ("p0", "da", "deadzone", "rollout", _STRENGTH, "none"),
    "da_masked_fixed_teacher": ("p0", "da", "soft", "fixed", _STRENGTH, "none"),
    # P0 -> da_hybrid isolates the direction rule on I (same beta term on N as P0).
    "da_hybrid": ("p0", "da_hybrid", "soft", "rollout", _STRENGTH, "none"),
    # Falsification of RQ1: does the SIGN of C carry information?
    "da_masked_flip": ("p0", "da", "soft", "rollout", _STRENGTH, "flip"),
    "da_masked_signshuffle": ("p0", "da", "soft", "rollout", _STRENGTH, "shuffle"),
}
LAMBDA_GRID = {"1e-3": 0.001, "3e-3": 0.003, "1e-2": 0.01}

# Same-context published baseline for the primary suite (RLCSD paper Table 8 values).
RLCSD_KEYS = {
    "method": "rlcsd",
    "correct_privileged_hint_source": "gt_cot",
    "kl_loss_coef": 0,
    "teacher_mode": "fixed",
    "rlcsd_tau": 1.3,
    "rlcsd_beta": 1.0,
    "rlcsd_lam": 0.5,
    "rlcsd_delta": 0.02,
    "rlcsd_eta": 0.5,
    "rlcsd_residual_clip_low": -2.0,
    "rlcsd_residual_clip_high": 2.0,
    "rlcsd_k_max": 4,
}

SUITES = {
    "math_deepmath_ocseo": ("qwen3_1_7b", PRIMARY, "outputs/math_deepmath_ocseo/Qwen3-1.7B", True),
    "math_dapo": ("qwen2_5_math_1_5b", SECONDARY, "outputs/math_dapo/Qwen2.5-Math-1.5B", False),
}


def _arm_cfg(prefix, base, out_root, arm, strength, name_suffix=""):
    score, actuator, direction, teacher, _, control = ARMS[arm]
    # DA arms: frozen per-batch tau = p90|C|. The 1-GPU smoke run measured |C| as heavy-tailed
    # (median 2e-8..7e-5, unstable; p90 0.063..0.079, stable), so the median made d a noisy sign.
    tau_mode = "batch_p90" if actuator in ("da", "da_hybrid") else "fixed"
    return {"method": "ocseo", **base,
            "ocseo_score": score, "ocseo_actuator": actuator, "ocseo_direction": direction,
            "ocseo_direction_control": control, "ocseo_tau_mode": tau_mode,
            "ocseo_teacher": teacher, **strength, **_KNOBS,
            "output_dir": f"./{out_root}/{arm}{name_suffix}", "experiment_name": f"{prefix}_{arm}{name_suffix}"}


def build_screen(prefix: str, base: dict, out_root: str) -> dict[str, dict]:
    """1-seed screen: every strength-bearing arm at each lambda (alpha = beta = lambda)."""
    files = {}
    for arm, spec in ARMS.items():
        if spec[4] is _ZERO:
            continue
        for tag, lam in LAMBDA_GRID.items():
            strength = {"ocseo_lambda": lam, "ocseo_alpha": lam, "ocseo_beta": lam}
            files[f"{prefix}_{arm}_lam{tag}"] = _arm_cfg(prefix, base, out_root, arm, strength, f"_lam{tag}")
    return files


def build_suite(prefix: str, base: dict, out_root: str, with_rlcsd: bool) -> dict[str, dict]:
    files = {}
    for arm, spec in ARMS.items():
        files[f"{prefix}_{arm}"] = _arm_cfg(prefix, base, out_root, arm, spec[4])
    if with_rlcsd:
        cfg = {**base, **RLCSD_KEYS, "output_dir": f"./{out_root}/rlcsd", "experiment_name": f"{prefix}_rlcsd"}
        cfg = {"method": cfg.pop("method"), **cfg}
        files[f"{prefix}_rlcsd"] = cfg
    return files


# Single-A100 smoke run (GPU 0): the primary setup with only what one GPU forces changed.
# 8 prompts x 8 rollouts per step, one PPO update per step; no validation, no checkpoints,
# no swanlab. Length is set on the command line (trainer.total_training_steps=N).
SMOKE_GPUS = "0"
SMOKE_ARMS = ("grpo", "da_masked")
SMOKE = {**PRIMARY, "n_gpus_per_node": 1, "ppo_mini_batch_size": 8, "use_swanlab": False,
         "val_before_train": False, "eval_steps": -1, "save_steps": -1}


# lambda calibration (GPU 0): da_masked at two strengths for 20 steps, same seed and the same
# sequential prompt order as the grpo smoke run, so entropy compares step by step.
CALIB_LAMBDAS = {"3e-2": 0.03, "1e-1": 0.1}
CALIB_STEPS = 20

# 200-step single-seed pilot (GPU 0): grpo vs da_masked, eval (mean@12 on AMC23/AIME24/AIME25)
# and a checkpoint every 50 steps, shuffled prompts (seed 1: both arms see the same prompts).
PILOT_STEPS = 200
# Calibration (20 steps): lambda 0.03 / 0.1 left entropy and reward unchanged; 0.1 raised the
# gradient norm 6% with no ill effect. 0.3 (~7% of the loss) is the pilot strength.
PILOT_LAMBDA = 0.3
# val_batch_size 143 = every eval problem in one vLLM batch: with 9 batches of 16 each batch waited
# for its longest (up to 38912-token) answer, and one evaluation took ~6.8 h on one A100.
PILOT = {**SMOKE, "shuffle": True, "eval_steps": 50, "save_steps": 50, "val_n": 12, "val_before_train": True,
         "val_dataset": "amc23,aime24,aime25", "val_batch_size": 143}
# Zero-strength baseline that still runs the scoring pass, so |C| and the d>0 / d<0 entropy
# split are logged for GRPO too (weights are 0: the update is exactly GRPO's).
_GRPO_SCORED = ("p0", "da", "soft", "rollout", _ZERO, "none")

# Fixed trainer args baked into a suite's run scripts (run length).
SUITE_ARGS = {
    "math_deepmath_ocseo_1gpu_calib": f"trainer.total_training_steps={CALIB_STEPS}",
    "math_deepmath_ocseo_1gpu_pilot": f"trainer.total_training_steps={PILOT_STEPS}",
}
ONE_GPU_SUITES = ("_1gpu_smoke", "_1gpu_calib", "_1gpu_pilot")


def build_calib() -> dict[str, dict]:
    out_root = "outputs/math_deepmath_ocseo_1gpu_calib/Qwen3-1.7B"
    files = {}
    for tag, lam in CALIB_LAMBDAS.items():
        strength = {"ocseo_lambda": lam, "ocseo_alpha": lam, "ocseo_beta": lam}
        files[f"qwen3_1_7b_da_masked_lam{tag}"] = _arm_cfg("qwen3_1_7b", SMOKE, out_root, "da_masked",
                                                           strength, f"_lam{tag}")
    return files


def build_pilot() -> dict[str, dict]:
    out_root = "outputs/math_deepmath_ocseo_1gpu_pilot/Qwen3-1.7B"
    saved = ARMS["grpo"]
    ARMS["grpo"] = _GRPO_SCORED
    try:
        files = {"qwen3_1_7b_grpo": _arm_cfg("qwen3_1_7b", PILOT, out_root, "grpo", _ZERO)}
    finally:
        ARMS["grpo"] = saved
    if PILOT_LAMBDA is not None:
        lam = PILOT_LAMBDA
        files["qwen3_1_7b_da_masked"] = _arm_cfg("qwen3_1_7b", {**PILOT, "val_before_train": False}, out_root,
                                                 "da_masked", {"ocseo_lambda": lam, "ocseo_alpha": lam,
                                                               "ocseo_beta": lam})
    return files


def build_smoke() -> dict[str, dict]:
    out_root = "outputs/math_deepmath_ocseo_1gpu_smoke/Qwen3-1.7B"
    return {f"qwen3_1_7b_{arm}": _arm_cfg("qwen3_1_7b", SMOKE, out_root, arm, ARMS[arm][4]) for arm in SMOKE_ARMS}


def build_all() -> dict[str, dict[str, dict]]:
    out = {suite: build_suite(*spec) for suite, spec in SUITES.items()}
    out["math_deepmath_ocseo_screen"] = build_screen(
        "qwen3_1_7b", PRIMARY, "outputs/math_deepmath_ocseo_screen/Qwen3-1.7B")
    out["math_deepmath_ocseo_1gpu_smoke"] = build_smoke()
    out["math_deepmath_ocseo_1gpu_calib"] = build_calib()
    out["math_deepmath_ocseo_1gpu_pilot"] = build_pilot()
    return out


_SCRIPT = """#!/usr/bin/env bash
# Generated by scripts/make_ocseo_configs.py. Defaults to the node's A100s.
export CUDA_VISIBLE_DEVICES="${{CUDA_VISIBLE_DEVICES:-{gpus}}}"
bash "$(dirname "$0")/../_run_verl.sh" configs/{suite}/{name}.yaml {extra}"$@"
"""


def main() -> int:
    import yaml

    for suite, files in build_all().items():
        cdir, sdir = ROOT / "configs" / suite, ROOT / "scripts" / suite
        cdir.mkdir(parents=True, exist_ok=True)
        sdir.mkdir(parents=True, exist_ok=True)
        for name, cfg in files.items():
            header = f"# Generated by scripts/make_ocseo_configs.py ({suite}). Edit the generator, not this file.\n"
            (cdir / f"{name}.yaml").write_text(header + yaml.safe_dump(cfg, sort_keys=False))
            script = sdir / f"run_{name}.sh"
            gpus = SMOKE_GPUS if suite.endswith(ONE_GPU_SUITES) else DEFAULT_GPUS
            extra = SUITE_ARGS[suite] + " " if suite in SUITE_ARGS else ""
            script.write_text(_SCRIPT.format(gpus=gpus, suite=suite, name=name, extra=extra))
            script.chmod(0o755)
            print(f"wrote configs/{suite}/{name}.yaml, scripts/{suite}/run_{name}.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
