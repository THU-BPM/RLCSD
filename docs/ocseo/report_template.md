---
title: "DA-OCSEO implementation — change report"
subtitle: "Directionally Adaptive Outcome-Conditioned Selective Entropy Optimization in the RLCSD / veRL codebase"
date: "{{DATE}} · branch `da-ocseo` · commit {{COMMIT}}"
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
and how it was tested. File references are `path:line` at commit {{COMMIT}}.

**Done:**

- the `ocseo` loss mode with all the comparison arms of proposal §7;
- the frozen scoring pass from π_old;
- success contexts;
- data preparation;
- generated arm configs and the launcher wiring;
- {{NTESTS}} CPU tests, including a real `update_policy` step on a tiny model.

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
{{MAPPING}}

# 4. One training step, in order (proposal §6 "Training order", supplement §4 A–E)

1. **Rollouts and reward (unchanged).** G = 8 rollouts per prompt are scored by the binary verifier `src/verl_reward.py`. GRPO advantages are computed as before.
2. **Success contexts (driver).** {{L:src/self_distill_main.py:if loss_mode == "ocseo":}} picks the q̂⁺ context.
   - `gt_cot` reuses the repo's GT path, which never drops rollouts. It sets `teacher_available = 1`, or 0 when the teacher prompt was truncated ({{L:src/self_distill_main.py:teacher_batch.batch["teacher_available"] = torch.from_numpy(~truncated)}}).
   - `self_rollout` uses the keep-all sibling path ({{L:src/self_distill_main.py:def _compute_ocseo_self_rollout_inputs}}). A rollout without a non-self successful sibling keeps its GRPO loss and abstains.
   - The global-entropy arm builds no contexts.
3. **Frozen scoring pass (actor).** {{L:third_party/verl/verl/workers/actor/dp_actor.py:def _ocseo_prepare}} runs under `no_grad` before the first optimizer step of the update, so the weights are exactly π_old.
   - For each micro-batch it forwards the ordinary prompt (p_t) and the success-context prompt (q̂⁺_t). The teacher weights are the live weights for `ocseo_teacher=rollout`, or the frozen initial shadow for `fixed`.
   - `token_scores` reduces the full vocabulary in position chunks to the per-token scalars P0, KL and C_t.
   - The full logits are freed immediately. The teacher prompts are then dropped from the batch.
4. **Frozen targets.** `build_frozen_targets` ({{L:src/ocseo/actor.py:def build_frozen_targets}}) turns the scores into the mask I_t, the direction d_t and a detached weight w_t per token, stored as `ocseo_weight`.
5. **Loss (actor minibatch loop).**
   - Per minibatch, `aux_denominator` all-reduces the number of valid tokens of successful rollouts ({{L:third_party/verl/verl/workers/actor/dp_actor.py:ocseo_den = aux_denominator}}).
   - Per micro-batch, `aux = Σ w_t·H_θ,t / N₊ · dp_size` is added to the unchanged vanilla GRPO loss ({{L:third_party/verl/verl/workers/actor/dp_actor.py:ocseo_aux = aux_loss_sum}}). H_θ is the **current, differentiable** entropy from the same forward pass. The `dp_size` factor cancels FSDP's gradient averaging, so the result equals ⟨·⟩₊ over the global minibatch.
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
{{FILES}}

# 7. Tests

The suite was run on CPU with PyTorch {{TORCH}}: **{{TESTRESULT}}**.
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

{{REVIEW}}

# 9. Decisions to check, and how to run

**Calls made on your behalf** (the full log is in the ledger):

{{RULINGS}}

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
