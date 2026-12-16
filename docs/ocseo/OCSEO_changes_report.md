---
title: "DA-OCSEO implementation — change report"
subtitle: "Directionally Adaptive Outcome-Conditioned Selective Entropy Optimization in the RLCSD / veRL codebase"
date: "2026-12-15 · branch `da-ocseo` · commit f53a552"
geometry: margin=2cm
fontsize: 10pt
colorlinks: true
header-includes:
  - \usepackage{longtable}
  - \usepackage{booktabs}
---

# 1. What this report covers

This report lists every change made to implement the DA-OCSEO training method from
*09_DA_OCSEO_Implementation.pdf*. It shows where each part of the proposal lives in the code
and how it was tested. File references are `path:line` at commit f53a552.

**Done:**

- the `ocseo` loss mode with all the comparison arms of proposal §7;
- the frozen scoring pass from π_old;
- success contexts;
- data preparation;
- generated arm configs and the launcher wiring;
- 60 CPU tests, including a real `update_policy` step on a tiny model.

**Not done:**

- the frozen-model forced-action diagnostic (§8, first paragraph). It is the next project.
- any GPU training run. The supplement §6 GPU gates are listed in §9 for you to run.

# 2. Experimental setup

At your request an RL-expert agent compared three setups: the proposal's §8 protocol, the
OPPO-paper setup and the RLCSD-paper setup. It chose the setup below.

| | **Primary pilot** (`configs/math_deepmath_ocseo`) | **Secondary** (`configs/math_dapo`) |
|---|---|---|
| Model | Qwen3-1.7B, thinking mode on | Qwen2.5-Math-1.5B (base, 4096 context) |
| Train data | DeepMath level 5–7 (`deepmath_filtered_level5_7`) | DAPO-Math-17k (deduplicated) |
| q̂⁺ success context | dataset GT reasoning + answer (`gt_cot`) | verified successful sibling (`self_rollout`) |
| Lengths (prompt / train / eval) | 2048 / 8192 / 38912 | 1024 / 2048 / 2048 |
| Eval | AMC23, AIME24, AIME25, MATH-500 (mean@12) | MATH-500, AIME24, AIME25 |
| Shared | lr 1e-6, AdamW wd 0.01, warmup 50, G = 8, 8 prompts/GPU, PPO mini-batch 16, KL 1e-3, training sampling temperature 1.0 with **no top-p/top-k truncation**, eval 0.6/0.95/20, rollout IS token/2.0, 6×A100 | same |

**Why not the OPPO setup.** An answer-only context barely changes the next-token
distribution, so C ≈ 0 at most positions.

**Why DAPO is only secondary.** Its sibling context abstains in any group with at most one
success.

# 3. How the idea maps to the code

| Proposal | What it says | Where it is coded | Tested by |
|---|---|---|---|
| §2 notation | p_t = π_old(·\|h_t); q̂⁺_t proxy from a success-conditioned prompt; binary R | `core.py:31`; `dp_actor.py:1129` | test_ocseo_da_update_runs_and_logs (parity) |
| §2 P0 mask | I_t = 1[q̂⁺(y_t) > trajectory mean] | `core.py:93` | test_mean_mask_rule |
| §2 R(I), ⟨·⟩₊ | ⟨[αI − β(1−I)]H⟩₊ over successful tokens | `core.py:159`; `actor.py:201` | test_aux_weights_table, test_all_fail_zero_aux |
| §3 detach | masks, directions, teacher scores detached | `core.py:30`; `core.py:192` | test_scores_no_grad, test_weights_are_detached_in_loss |
| §5 proposition | e = −p⊙(log p + H), C = ⟨q⁺ − p, e⟩, ⟨∇V, e⟩ = V·C | `core.py:69` | test_alignment_identity |
| §5.1 example | p=(.7,.3), Q=(.2,.9) → C ≈ .1276; swap → C < 0 | `core.py:31` | test_worked_example |
| §6 direction | d = tanh(Ĉ/τ) frozen; hard sign; dead zone | `core.py:117`; `actor.py:173` | test_direction_modes, test_batch_p90_tau |
| RQ1 (§1) | does C give the correct direction? (falsification) | `core.py:136` | test_control_direction_flip_and_shuffle |
| §6 loss | minimise L_RL − λ⟨I d H⟩₊ with current entropy | `dp_actor.py:1682`; `core_algos.py:1356` | test_entropy_gradient_direction, test_positive_strength_changes_update |
| §6 abstain | no usable score → no auxiliary | `core.py:81`; `contexts.py:24` | test_single_success_abstains_keeps_all, test_nonfinite_scores_abstain |
| §6 logging | selected fraction, aux loss, cost | `actor.py:215` | test_metrics_keys |
| §7 arms | P0, random, KL, global, DA everywhere, DA masked, variants | `make_ocseo_configs.py:106` | test_primary_suite, test_secondary_suite |
| §8 protocol | G=8, identical settings across arms, 3 paired seeds | `make_ocseo_configs.py:27`; `_run_verl.sh:543` | test_arms_share_base_settings |
| Supp. §3.1 | alignment from frozen ordinary + positive distributions | `dp_actor.py:1180` | test_chunked_equals_dense |
| Supp. §3.2 | config switch; store scalars not logits; RLSD modulation off | `actor.py:154`; `dp_actor.py:1191` | test_settings_validation |
| Supp. §3.3 | α=β=0 equivalence, all-fail, padding, detach, gradient direction | `test_core.py:174` | test_zero_strength_reproduces_baseline_update, test_padding_invariance |
| Supp. §4 D | global numerator/denominator under DDP | `dp_actor.py:1320` | test_aux_denominator_single_process |
| Supp. §6 CPU gates | shape, detach, finite grads, no-op for unavailable data | `test_core.py:241` | all of tests/ocseo |

# 4. One training step, in order (proposal §6 "Training order", supplement §4 A–E)

1. **Rollouts and reward (unchanged).** G = 8 rollouts per prompt are scored by the binary verifier `src/verl_reward.py`. GRPO advantages are computed as before.
2. **Success contexts (driver).** `src/self_distill_main.py:1111` picks the q̂⁺ context.
   - `gt_cot` reuses the repo's GT path, which never drops rollouts. It sets `teacher_available = 1`, or 0 when the teacher prompt was truncated (`src/self_distill_main.py:1176`).
   - `self_rollout` uses the keep-all sibling path (`src/self_distill_main.py:1181`). A rollout without a non-self successful sibling keeps its GRPO loss and abstains.
   - The global-entropy arm builds no contexts.
3. **Frozen scoring pass (actor).** `third_party/verl/verl/workers/actor/dp_actor.py:1129` runs under `no_grad` before the first optimizer step of the update, so the weights are exactly π_old.
   - For each micro-batch it forwards the ordinary prompt (p_t) and the success-context prompt (q̂⁺_t). The teacher weights are the live weights for `ocseo_teacher=rollout`, or the frozen initial shadow for `fixed`.
   - `token_scores` reduces the full vocabulary in position chunks to the per-token scalars P0, KL and C_t.
   - The full logits are freed immediately. The teacher prompts are then dropped from the batch.
4. **Frozen targets.** `build_frozen_targets` (`src/ocseo/actor.py:130`) turns the scores into the mask I_t, the direction d_t and a detached weight w_t per token, stored as `ocseo_weight`.
5. **Loss (actor minibatch loop).**
   - Per minibatch, `aux_denominator` all-reduces the number of valid tokens of successful rollouts (`third_party/verl/verl/workers/actor/dp_actor.py:1320`).
   - Per micro-batch, `aux = Σ w_t·H_θ,t / N₊ · dp_size` is added to the unchanged vanilla GRPO loss (`third_party/verl/verl/workers/actor/dp_actor.py:1682`). H_θ is the **current, differentiable** entropy from the same forward pass. The `dp_size` factor cancels FSDP's gradient averaging, so the result equals ⟨·⟩₊ over the global minibatch.
6. **Optimizer step.** The fixed shadow is never refreshed.

# 5. The arms of §7 (`scripts/make_ocseo_configs.py`)

| Arm | mask (`ocseo_score`) | actuator | direction | teacher | per-token weight w_t |
|---|---|---|---|---|---|
| `grpo` (zero-strength gate) | – | global | – | – | 0 |
| `global_entropy` | – | global | – | – | −λ on every valid token of every rollout |
| `p0` (P0) | p0 | plain | – | π_old | α·I − β·(1−I) |
| `random` | random, same count as P0 | plain | – | π_old | α·I − β·(1−I) |
| `kl` (KL selective) | kl | plain | – | π_old | α·I − β·(1−I) |
| `da_all` (DA everywhere) | none | da | soft | π_old | −λ·d_t |
| `da_masked` (**main**) | p0 | da | soft | π_old | −λ·I·d_t |
| `da_masked_hard` / `_deadzone` | p0 | da | hard / deadzone | π_old | −λ·I·sign(C)[·1(abs(C) > δ)] |
| `da_masked_fixed_teacher` | p0 | da | soft | fixed initial weights | −λ·I·d_t |
| `da_hybrid` | p0 | da_hybrid | soft | π_old | −λ·I·d_t − β·(1−I) (P0 with only the rule on I changed) |
| `da_masked_flip` | p0 | da, control **flip** | soft | π_old | +λ·I·d_t (sign reversed) |
| `da_masked_signshuffle` | p0 | da, control **shuffle** | soft | π_old | −λ·I·abs(d_t)·(random permuted sign) |
| `rlcsd` (primary only) | published RLCSD, same GT-CoT context | | | | |

Minimising Σ w_t H_t with w_t = −λ d_t **raises** entropy where C_t > 0 and lowers it where
C_t < 0. This is the sign of the proposition (§5) and is pinned by `test_entropy_gradient_direction`.

**DA arms use a per-batch τ = 90th percentile of abs(C).** τ is computed over score-valid
tokens (`ocseo_tau_mode: batch_p90`), frozen per batch and logged as `ocseo/tau`. The
1-GPU smoke run showed abs(C) is heavy-tailed: its median moved between 2e-8 and 7e-5 from
batch to batch, so the earlier median rule (`batch_median`, still available) turned d into a
noisy sign, while the 90th percentile stayed at 0.063–0.079. With the p90 rule, large-C tokens
get abs(d) ≈ 0.76 and noise-level C gets d ≈ 0.

**Entropy split (mechanism check).** Every scored step logs the frozen old-policy entropy on
selected tokens with d > 0 and with d < 0 (`ocseo/entropy_dpos_mean`, `ocseo/entropy_dneg_mean`).
If DA works as designed, the first rises and the second falls relative to a zero-strength run.

**Falsification controls.** The flip and shuffle arms test RQ1 directly: does the *sign* of
C carry information beyond an entropy bonus on successful tokens?

**λ screen.** `configs/math_deepmath_ocseo_screen/` holds a 1-seed screen of every arm at
λ ∈ {1e-3, 3e-3, 1e-2}, with α = β = λ for the plain arms. `ocseo/weight_mass` (Σ abs(w) / N)
lets you compare effective strengths across arms.

**Interpreting two arms.** The RLCSD arm keeps its paper's KL = 0. The fixed-teacher arm
mixes the context effect with drift from θ₀ to θ_old.

# 6. Changed and new files

| File | Change |
|---|---|
| `src/ocseo/core.py` | **new** framework-neutral kernels: scores, masks, direction, weights, loss numerator |
| `src/ocseo/actor.py` | **new** settings, frozen targets, global denominator, metrics (no veRL imports) |
| `src/ocseo/contexts.py` | **new** keep-all sibling assignment, context mode |
| `src/ocseo/__init__.py` | **new** package |
| `src/self_distill_main.py` | `ocseo` in distill modes; q̂⁺ context routing; keep-all sibling builder; `math500` source |
| `third_party/verl/verl/workers/actor/dp_actor.py` | teacher mode for ocseo; scoring pass `_ocseo_prepare`; global denominator; auxiliary added to loss |
| `third_party/verl/verl/trainer/ppo/core_algos.py` | `ocseo` registered as the vanilla GRPO surrogate |
| `third_party/verl/verl/workers/config/actor.py` | `ocseo_*` policy-loss fields |
| `third_party/verl/verl/utils/dataset/rl_dataset.py` | `math500` uses the repo prompt |
| `scripts/_run_verl.sh` | accepts `ocseo`; forwards `ocseo_*`; `seed`; DP size from `n_gpus_per_node` |
| `scripts/make_ocseo_configs.py` | **new** generates all arm configs + run scripts |
| `scripts/prepare_ocseo_data.py` | **new** MATH-500 eval sets, DAPO-Math-17k train set |
| `configs/math_deepmath_ocseo/*.yaml` | **new** 14 primary-suite arm configs (13 ocseo arms + RLCSD; generated) |
| `configs/math_deepmath_ocseo_screen/*.yaml` | **new** 36 one-seed λ-screen configs (generated) |
| `configs/math_dapo/*.yaml` | **new** 13 secondary-suite arm configs (generated) |
| `scripts/math_deepmath_ocseo*/, scripts/math_dapo/` | **new** run scripts (generated) |
| `tests/ocseo/*.py` | **new** CPU test suite |
| `docs/superpowers/specs, docs/superpowers/plans` | design doc and implementation plan |
| `docs/ocseo/` | this report and its generator |

# 7. Tests

The suite was run on CPU with PyTorch 2.14.1: **60 passed in 18.90s**.
Command: `PYTHONPATH=<deps>:third_party/verl:. python3 -m pytest tests/ocseo -q`.

| Test file | What it checks |
|---|---|
| `tests/ocseo/test_core.py` | §5.1 worked example (C ≈ .1276, sign flip); the identity ⟨∇V, e⟩ = V·C via autograd; chunked = dense kernel; no gradient through scores; non-finite teacher rows abstain; P0 rule; random-mask count; direction modes; weight table; zero strength = no-op; all-fail = 0; padding invariance; weights detached; entropy moves in the direction of d; finite gradients at extreme logits |
| `tests/ocseo/test_actor_helpers.py` | config validation; DA-masked weights; a lone success abstains but keeps its row; global arm; "everywhere" mask; random vs P0 counts; denominator; metrics |
| `tests/ocseo/test_actor_integration.py` | real `DataParallelPPOActor.update_policy` on a tiny Qwen2 (CPU, gloo): runs and logs, π_old parity < 1e-4, zero strength = baseline update, λ > 0 changes the update (mutation-checked), fixed-teacher shadow, missing teacher inputs raise |
| `tests/ocseo/test_contexts.py` | sibling never self; keep-all; no-success groups; determinism |
| `tests/ocseo/test_prepare_data.py` | DAPO dedupe and instruction strip; MATH-500 rows; eval-set merge |
| `tests/ocseo/test_configs.py` | every arm shares the base settings; exact arm table incl. controls and τ mode; untruncated training sampling; λ screen; committed configs equal the generator output; launcher accepts `ocseo` |

# 8. Review by the RL-expert agent and what was done

A fresh RL-expert agent reviewed commits `0f66611..5afae52` against the proposal. It read the
code only and made no edits.

**Judged correct and left unchanged:**

- the signs of the loss;
- the C formula, including 0·log 0;
- the P0 rule;
- that every statistic is frozen and computed from π_old before any optimizer step;
- the averaging over minibatches and GPUs (⟨·⟩₊ with an all-reduced denominator × dp_size);
- the teacher–student position alignment and the shared temperature;
- abstention without dropping any rollout;
- the config generator, including its drift test.

| Severity | Finding | What was done |
|---|---|---|
| Critical | No arm tests whether the *sign* of C matters | **Fixed.** Added the arms `da_masked_flip` and `da_masked_signshuffle`, backed by `control_direction` |
| Important | P0 vs DA-masked changes two things at once | **Fixed.** Added the arm `da_hybrid`, which keeps P0's β term |
| Important | τ = 0.05 may leave DA inert (abs(C) is about 1e-3) | **Fixed.** per-batch τ in every DA arm (first the median; after the 1-GPU smoke run the 90th percentile, `batch_p90`); `ocseo/tau` logged |
| Important | top-p 0.95 / top-k 20 sampling clashes with full-softmax entropy | **Fixed.** Training sampling is untruncated in every arm; eval is unchanged |
| Important | A truncated teacher prompt loses the problem statement | **Fixed.** Such a rollout now abstains; `ocseo_ctx/teacher_truncated_frac` is logged |
| Important | The sibling context said "answer: successful rollout" | **Fixed.** It now uses the real GT answer |
| Important | Arm strengths are not comparable | **Fixed.** Added the `ocseo/weight_mass` metric and the λ-screen suite |
| Important | bf16 logit noise floor in C | **Not changed in code.** It needs the diagnostic's null-context control; the dead-zone arm can then use its p90 |
| Important | Scoring-pass memory at 8192 tokens + long CoT | **Not changed in code.** It fits an A100-80GB at micro-batch 1; peak memory is a GPU gate |
| Minor | P0 may select near-deterministic tokens | Deferred: report abs(C) by mask class in the diagnostic |
| Minor | No runtime check that aligned teacher ids = responses | Deferred |
| Minor | `actor/ocseo_aux_loss` scaling across GPUs | Deferred: check on GPU |
| Minor | RLCSD KL 0 vs 1e-3; fixed teacher mixes in drift; include `ocseo/score_time_s` in GPU-hours | Stated in §5 and §9 of this report |


# 9. Decisions to check, and how to run

**Calls made on your behalf** (the full log is in the ledger):

1. **Setup.** The primary pilot is the RL-expert agent's choice: Qwen3-1.7B on DeepMath with a GT-CoT context. Your proposal's DAPO / Qwen2.5-Math-1.5B protocol is kept as the secondary suite.
2. **GRPO baseline.** `grpo` is `ocseo` at zero strength on the same legacy worker. The repo's own `grpo` runs on a different worker implementation.
3. **Teacher.** The main teacher is π_old: the live weights, scored before the first optimizer step. The fixed-teacher arm uses a frozen copy of the initial weights.
4. **Denominator.** ⟨·⟩₊ counts every valid token of successful rollouts, including abstained ones, which contribute 0.
5. **Global-entropy arm.** It applies to all rollouts, not only successful ones.
6. **Random mask.** It selects the same number of positions per trajectory as P0.
7. **GPUs and batch size.** 6×A100, so a step has 48 prompts × 8 rollouts (the RLCSD paper used 64 prompts). `_run_verl.sh` now takes the data-parallel size from `n_gpus_per_node`; the default of 8 leaves the existing configs unchanged.
8. **Seeds.** `seed` sets the dataloader seed and the random-mask seed. vLLM sampling stays unseeded, as in the repo.
9. **λ default.** λ = α = β = 0.01 is a placeholder; use the λ screen to choose.
10. **RLCSD arm.** It is included as the same-context published baseline, with its paper's settings (KL 0, fixed teacher).
11. **Not done.** The optional auxiliary gradient-norm metric from the design was dropped; `ocseo/weight_mass` takes its place.


**Run order:**

1. `python scripts/download_data.py --dataset deepmath_filtered_level5_7 --split train`
2. `python scripts/download_data.py --dataset amc23+aime24+aime25 --split val`
3. `python scripts/prepare_ocseo_data.py --out data/verl`
4. `bash scripts/math_deepmath_ocseo/run_qwen3_1_7b_grpo.sh`, then the other arms.

**GPU gates still to run:**

- the `grpo` arm matches a plain GRPO curve;
- `ocseo/old_lp_parity_max` ≈ 0;
- the auxiliary at 1 GPU equals the auxiliary at 6 GPUs;
- peak memory of the scoring pass at 8192 tokens;
- `ocseo/score_time_s` as a share of the step time.
