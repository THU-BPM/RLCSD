# DA-OCSEO training method — design

Date: 2026-12-15 · Branch: `da-ocseo` · Source: `09_DA_OCSEO_Implementation.pdf` (proposal pp. 1–3, implementation supplement pp. 4–8)

## 1. Intent

Implement the *Directionally Adaptive Outcome-Conditioned Selective Entropy Optimization* (DA-OCSEO) training method from the proposal inside this RLCSD/veRL repo, together with the comparison arms of proposal §7, so the §8 training pilot (DAPO-Math-17k, Qwen2.5-Math-1.5B, GRPO group size 8, eval MATH-500 + AIME24/25) can be run. The author will review the code and a short PDF mapping each part of the idea to the code.

The method: for each token of a **successful** rollout, compute from frozen weights the alignment
`Ĉ_t = ⟨q̂⁺_t − p_t, e_t⟩`, `e_t = −p_t ⊙ (log p_t + H(p_t))`, where `p_t = π_old(·|h_t)` and `q̂⁺_t` is π_old prompted with a verified success context. Freeze `d_t = tanh(Ĉ_t/τ)` and minimise `L_GRPO − λ ⟨I_t d_t H_θ,t⟩₊`, with `H_θ,t` the *current, differentiable* entropy and `⟨·⟩₊` the mean over valid tokens of successful rollouts. By the proposition (§5) this moves entropy in the direction that locally increases success probability.

## 2. Goals / non-goals / anti-goals

**Goals**
- New loss mode `ocseo` with switches covering every §7 arm: P0 mask, random mask, KL selective entropy, global entropy, DA everywhere, DA masked; plus §6 direction variants (soft tanh, hard sign, dead zone) and the teacher condition (π_old vs fixed).
- Exact frozen scores: p and q̂⁺ come from the weights that generated the rollouts, for every minibatch.
- Base GRPO loss untouched; auxiliary added on top. With λ=α=β=0 the run is numerically the GRPO baseline.
- DAPO-Math-17k / MATH-500 / AIME24/25 data prep; Qwen2.5-Math-1.5B configs for every arm.
- CPU acceptance tests (supplement §6 CPU gates + supplement §3 item 3).
- Logging per proposal §6: selected fraction, abstain fraction, direction sign stats, |Ĉ| stats, aux loss, scoring-pass cost.
- Short PDF: change list, file:line, mapping to proposal sections.

**Non-goals (this round)**
- The forced-action diagnostic (proposal §8 first paragraph, §7 sign accuracy / regret vs true C). Next project.
- Failure-conditioned branch (q̂⁻), two-sided score. Not needed by DA (proposal asks "without a failure-conditioned pass").
- Running GPU training. Code will be CPU-tested only; GPU gates are listed for the author to run.
- New Megatron / new-engine worker path. Only the legacy FSDP `dp_actor` path the repo already requires for self-distillation.

**Anti-goals (would be failure even if it runs)**
- Any score, mask or direction carrying gradient into the actor.
- p or q̂⁺ taken from weights other than the rollout snapshot in the main condition (e.g. detached *current* logits after earlier minibatch steps).
- The GRPO loss of failed rollouts or of rollouts without a teacher context being dropped or altered (the repo's existing `self_rollout` path *filters* such rollouts out — must not happen here).
- Missing teacher evidence treated as zero evidence (must abstain).
- RLSD/RLCSD advantage modulation active in any OCSEO arm.

## 3. Constraints found in the repo

- Self-distillation losses are registered in `third_party/verl/verl/trainer/ppo/core_algos.py` via `@register_policy_loss`; selected by `actor.policy_loss.loss_mode`, which `scripts/_run_verl.sh` sets from the config's `method:`.
- Teacher contexts are built on the driver in `src/self_distill_main.py::_compute_teacher_log_probs` → tokenised `teacher_input_ids/attention_mask/position_ids` in the batch; the teacher forward runs inside the actor (`dp_actor.py::update_policy`, `_teacher_forward`).
- `_compute_self_rollout_teacher_inputs` picks a random verified-successful sibling (excluding self) per rollout; for non-`srpo` modes it filters out rollouts without one. `srpo` instead keeps all and sets `teacher_available`.
- Only sampled-token `old_log_probs` are stored; no full π_old distribution. With `ppo_mini_batch_size < train batch`, later minibatches are off-policy.
- Legacy actor aggregates loss per micro-batch (`global_batch_info` empty → local token mean) then scales by `loss_scale_factor`.
- `_forward_micro_batch(..., calculate_entropy=True)` returns differentiable entropy; `return_all_logps=True` returns full-vocab log-probs (already used by OPSD at 16k length).
- Qwen2.5-Math-1.5B: base model, `max_position_embeddings=4096`. Rollout prompt must use the repo's Base (no-thinking, `\boxed{}`) path.
- DAPO-Math-17k has final answers only, no reference solutions → success context must be a verified sibling rollout.
- No torch on the host Python; CPU tests need a local venv with CPU torch.

## 4. Approaches considered

**Where the frozen scores are computed** (author picked 1)
1. **Scoring pass at start of `update_policy`, before the first optimizer step** *(chosen)*. Weights equal π_old; no-grad forward of actor on the ordinary prompt and on the success-context prompt; chunked full-vocab reduction to per-token scalars; stored in the update batch. Exact for all minibatches, no logits stored, π_old teacher for free. Cost ≈ 2 extra forwards/sample.
2. Same computation inside the old-log-prob worker call. Equally exact, but widens changes across the worker RPC interface and ray trainer.
3. On-the-fly with detached current logits (as `rlsd`). Cheapest but p ≠ π_old after the first minibatch — violates the proposition's frozen-direction assumption. Rejected.

**Data / model** (author picked): proposal protocol — DAPO-Math-17k, Qwen2.5-Math-1.5B, MATH-500 + AIME24/25 — over the repo's DeepMath/Qwen3 setup.

**Scope** (author picked): training method first; diagnostic later.

## 5. Design

### 5.1 Data flow per training step
1. Rollout (unchanged): G=8 rollouts/prompt, binary verifier reward (`src/verl_reward.py`, unchanged rule).
2. GRPO advantages (unchanged; `algorithm.adv_estimator=grpo`).
3. Driver, `_compute_teacher_log_probs` (`src/self_distill_main.py`): for `loss_mode == "ocseo"`, build success contexts with the **keep-all** variant of `_compute_self_rollout_teacher_inputs` (srpo-style): every rollout keeps its place; rollouts with a non-self successful sibling get that sibling as context and `teacher_available=1`; others get a placeholder context and `teacher_available=0`. No batch filtering. If `ocseo_score=none` and actuator does not need scores (global entropy, plain-everywhere), skip context building entirely.
4. Actor, `update_policy` (`dp_actor.py`): if `loss_mode == "ocseo"` and scores are needed, **scoring pass** over the whole update batch in micro-batches under `torch.no_grad()` *before any optimizer step*:
   - student forward on ordinary inputs, `return_all_logps=True` → `log p_t` (B,T,V)
   - teacher forward on `teacher_*` inputs with `align_response_by_mask=True` → `log q̂⁺_t`; teacher weights = current actor (π_old) when `ocseo_teacher=rollout`, or the frozen shadow when `ocseo_teacher=fixed` (reuses `_teacher_forward_context`)
   - `ocseo/scoring.py::token_scores` reduces in position chunks to (B,T) fp32: `p0 = q̂⁺(y_t)`, `kl = KL(q̂⁺‖p)`, `alignment = Ĉ_t`, plus `old_lp_check = log p(y_t)` for parity logging
   - stored as `ocseo_p0, ocseo_kl, ocseo_alignment` in the batch; full logits freed immediately.
   - `ocseo_score_valid = response_mask ∧ teacher_available ∧ R==1 ∧ finite(scores)`.
5. Masks and directions computed once from the stored scalars (detached), per trajectory over `ocseo_score_valid` positions (`ocseo/core.py`).
6. Normal minibatch loop: base `vanilla` (GRPO/PPO-clip) loss exactly as `grpo`, plus `ocseo` auxiliary using current differentiable `entropy` from the same forward.
7. Optimizer step; teacher shadow (only for `fixed`) unchanged.

### 5.2 Loss
Per micro-batch: `aux = Σ_{b,t} w_{b,t} · H_θ,{b,t} / N₊`, added to `pg_loss` before `loss_scale_factor`.
- `N₊` = number of valid tokens of successful rollouts **in the whole minibatch across DP ranks** (all-reduced once per minibatch), times the micro-batch→minibatch scaling used by the actor, so `aux` equals the proposal's ⟨·⟩₊ over the global minibatch regardless of micro-batching/DP. Denominator counts all successful valid tokens (abstained positions included, contributing 0) — matches proposal §2 definition "total valid-token count" of successful trajectories. *(builder's call, see §7)*
- Weights `w` by actuator:
  - `plain` (P0 / KL / random arms; proposal §2 R(I)): `w = α·I − β·(1−I)` on successful valid tokens.
  - `da` (§6): `w = −λ · I · d`.
  - `da_hybrid` (supplement kernel): `w = −λ·I·d − β·(1−I)`.
  - `global` (global entropy arm): `w = −λ` on all valid tokens of **all** rollouts (ordinary entropy bonus), no scoring pass.
- Masks `I` (`ocseo_score`):
  - `p0`: `I = 1[q̂⁺(y_t) > mean_t q̂⁺(y_t)]` over score-valid positions of the trajectory (proposal §2).
  - `kl`: same with `kl` score.
  - `random`: per trajectory, select uniformly at random the same number of positions P0 would select (matched fraction); seeded by step.
  - `none` ("everywhere"): `I = score_valid`.
- Direction `d` (`ocseo_direction`): `soft` `tanh(Ĉ/τ)`; `hard` `sign(Ĉ)`; `deadzone` `sign(Ĉ)·1[|Ĉ|>δ]`.
- Positions without a usable score (`teacher_available=0`, non-finite) get `I=0, d=0` → no aux (abstain). For `plain`, abstained positions also get no β term.

### 5.3 Config (read via `_sd_cfg` from `actor.policy_loss`, passed by `_run_verl.sh`)
`ocseo_score: p0|kl|random|none`, `ocseo_actuator: plain|da|da_hybrid|global`, `ocseo_direction: soft|hard|deadzone`, `ocseo_teacher: rollout|fixed`, `ocseo_lambda`, `ocseo_alpha`, `ocseo_beta`, `ocseo_tau`, `ocseo_deadzone`, `ocseo_score_chunk` (positions per reduction chunk). Defaults: λ=α=β=0.01, τ=0.05, δ=0.01 (supplement kernel values; *builder's call*, flagged as to-tune).

### 5.4 Arms (configs `configs/math_dapo/qwen2_5_math_1_5b_*.yaml` + `scripts/math_dapo/run_*.sh`)
| Arm | method | score | actuator | direction |
|---|---|---|---|---|
| GRPO baseline | grpo | – | – | – |
| P0 (proposal P0) | ocseo | p0 | plain | – |
| Random mask | ocseo | random | plain | – |
| KL selective | ocseo | kl | plain | – |
| Global entropy | ocseo | none | global | – |
| DA everywhere | ocseo | none | da | soft |
| DA masked (main) | ocseo | p0 | da | soft |
| DA masked, hard / deadzone | ocseo | p0 | da | hard / deadzone |
| DA masked, fixed teacher | ocseo | p0 | da | soft, `ocseo_teacher=fixed` |
All share rollout temperature, max length, group size 8, optimizer, seed list (3 paired seeds via `seed:` key).

### 5.5 Data
`scripts/prepare_dapo_math.py`: downloads `BytedTsinghua-SIA/DAPO-Math-17k` (dedupe the repeated rows by prompt → ~17k), strips DAPO's own "Answer: $Answer" instruction, stores `extra_info.problem`, `reward_model.ground_truth`, `data_source=dapo_math_17k` in the repo's parquet layout `data/verl/dapo_math_17k/train.parquet`. Val: `HuggingFaceH4/MATH-500` (`data_source=math500`) + AIME24/25 rows taken from the repo's existing `amc23+aime24+aime25` val parquet → `data/verl/math500+aime24+aime25/val.parquet`. Add `math500` to `MATH_DATA_SOURCES`. Prompt via repo Base path (no thinking).

### 5.6 Logging (`ocseo/*` metrics)
selected fraction (of score-valid), abstain fraction (successful valid tokens without score), success-token fraction, mean/percentiles of Ĉ and |Ĉ|, fraction d>0 / d<0 / zero, mean H on selected vs non-selected, aux loss, scoring-pass wall time, parity `|log p(y_t) − old_log_probs|` mean/max. Optional `ocseo_log_aux_grad_norm` (extra backward on a separate graph; off by default).

### 5.7 Code layout
- `src/ocseo/core.py`: framework-neutral kernels adapted from supplement p.7–8 (`token_scores` chunked, `mean_mask`, `random_matched_mask`, `direction`, `aux_weights`, `aux_loss`), bug in `09_DA_OCSEO.py` dead branch removed.
- `third_party/verl/verl/trainer/ppo/core_algos.py`: `@register_policy_loss("ocseo")` = vanilla loss + aux.
- `third_party/verl/verl/workers/actor/dp_actor.py`: scoring pass, select new batch keys, pass `entropy` + score tensors to the loss.
- `third_party/verl/verl/workers/config/actor.py`: new `ocseo_*` fields.
- `src/self_distill_main.py`: `ocseo` in `DISTILL_LOSS_MODES`; keep-all success contexts; skip when not needed.
- `scripts/_run_verl.sh`: accept `method: ocseo`, forward `ocseo_*` keys.
- `tests/ocseo/test_core.py`: CPU gates.
- `docs/ocseo_changes.pdf` (+ source) for review.

### 5.8 CPU acceptance tests
Worked example (p=(.7,.3), Q=(.2,.9) → Ĉ≈.1276, swapped sign flips); alignment identity ⟨∇_zV, e⟩ = V·C on random logits via autograd; entropy-gradient direction (one SGD step on aux raises H where d>0, lowers where d<0); λ=α=β=0 → aux==0 and zero grad; all-fail batch → aux==0; padding invariance (extra pad positions/zero-mask replicas don't change aux); scores/directions carry no grad (`requires_grad False`; teacher logits with grad → no grad flows); chunked reduction == dense reference; abstain positions contribute nothing; random mask matches P0 count; finite gradients with extreme logits.

### 5.9 GPU gates (for the author; not run here)
Zero-strength run reproduces GRPO curve; parity metric ≈ 0; batch-size-1 vs DP aux equality; peak memory with `ocseo_score_chunk`.

## 6. Decided by the author
- Training method + arms first; diagnostic is the next project.
- Protocol data/model: DAPO-Math-17k, Qwen2.5-Math-1.5B, MATH-500 + AIME24/25.
- Scores from a no-grad scoring pass at the start of the actor update.
- Length budget for the 4096-token model: `max_prompt_length` 1024, `max_completion_length` 2048 (rollout and val), teacher total budget 4096 so problem + sibling solution + scored response fit untruncated in nearly all cases; truncation stays logged via the existing `teacher_prompt_truncated` metric. Identical across all arms.

## 7. Left to the builder / builder's calls
- Exact chunk size default and memory tuning.
- Denominator of ⟨·⟩₊ includes abstained successful tokens (proposal §2 definition).
- Default coefficients (supplement values) — to be tuned per proposal §8.
- Random-mask RNG seeding scheme.
- Scoring pass uses the rollout temperature (1.0) for both p and q̂⁺, so p matches `old_log_probs`.
- Teacher (success-context) prompt reuses the repo's `build_teacher_messages` `solution_answer` template with the sibling's response text, as the existing `self_rollout` path does.
