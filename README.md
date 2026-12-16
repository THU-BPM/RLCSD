<div align="center">

# DA-OCSEO

### Directionally Adaptive Outcome-Conditioned Selective Entropy Optimization for RL on reasoning models

*Entropy regularization that learns, token by token, whether exploring more or committing harder is what leads to success.*

**Status:** implementation complete and tested · single-GPU pilot running · no accuracy results yet

</div>

---

## The idea in one paragraph

Entropy bonuses in RL for LLM reasoning push the policy toward **more** exploration everywhere, or at
hand-picked positions. That ignores which way entropy *should* move at a given token. Sometimes the
right move is to spread probability over alternatives; sometimes it is to commit to the action that
leads to success. **DA-OCSEO derives that direction from the model itself.** At each token of a
successful rollout it compares the policy's ordinary next-token distribution $p_t$ with the
distribution $\hat q^+_t$ the same model produces when it is shown a successful solution. The alignment
$C_t$ between that shift and the entropy gradient says whether raising entropy at this token raises
the chance of success. The regularizer then **raises entropy where $C_t > 0$ and lowers it where
$C_t < 0$**, on top of an unchanged GRPO update.

## Main contributions

1. **An outcome-conditioned direction for entropy.** A per-token score
   $C_t = \langle \hat q^+_t - p_t,\ \nabla_z H(p_t) \rangle$, with a proposition showing that $C_t$ is,
   up to a positive factor, the first-order effect of an entropy step on the probability of success.
2. **A directionally adaptive regularizer.** $d_t = \tanh(C_t/\tau)$ signs a selective entropy term.
   It is frozen from $\pi_{\text{old}}$, applied to the current differentiable entropy, and restricted
   to tokens of successful rollouts selected by the P0 mask.
3. **An efficient, exact implementation in veRL.** One no-grad scoring pass per update reduces the
   full vocabulary in position chunks to a few scalars per token. Normalization is correct under
   FSDP data parallelism, and the regularizer abstains wherever no usable score exists.
4. **A falsification-ready experiment suite.** 13 arms isolate each design choice, including
   **sign-flip** and **sign-shuffle** controls that test whether the *sign* of $C_t$ carries
   information, plus a zero-strength gate that reproduces GRPO exactly.
5. **A first empirical finding.** $|C_t|$ is extremely heavy-tailed (median about $10^{-6}$, 90th
   percentile about $0.07$), so the temperature $\tau$ must be set from the tail, not the median. See
   [Status and first measurements](#status-and-first-measurements).

## Method

### Notation

For a prompt $x$, the policy $\pi_{\text{old}}$ samples $G=8$ rollouts that a verifier scores with a
binary reward. At position $t$ of a rollout with history $h_t$ and emitted token $y_t$:

| Symbol | Meaning |
|---|---|
| $p_t = \pi_{\text{old}}(\cdot \mid h_t)$ | ordinary next-token distribution |
| $\hat q^+_t = \pi_{\text{old}}(\cdot \mid h_t, \text{success context})$ | the same model prompted with a successful solution, a proxy for the success-conditioned distribution |
| $H(p) = -\sum_a p(a)\log p(a)$ | entropy |
| $e_t = \nabla_z H(p_t) = -p_t \odot (\log p_t + H(p_t))$ | entropy gradient in logit space |
| $C_t = \langle \hat q^+_t - p_t,\ e_t \rangle$ | **alignment**: does the success context move $p_t$ along the entropy gradient? |
| $\langle\cdot\rangle_+$ | mean over valid tokens of **successful** rollouts |

### Why $C_t$ is the right direction

Let $Q(a)$ be the probability of eventually succeeding after emitting $a$, and
$V = \sum_a p(a)\,Q(a)$. By Bayes, the success-conditioned distribution is
$q^+(a) = p(a)\,Q(a)/V$. Then

$$\big\langle \nabla_z V,\ \nabla_z H(p) \big\rangle \;=\; V \cdot C, \qquad C = \langle q^+ - p,\ e \rangle .$$

So **$C_t > 0$ exactly when a small step that raises entropy also raises the probability of success**,
and $C_t < 0$ when committing harder is what helps. The identity is checked numerically in
`tests/ocseo/test_core.py::test_alignment_identity`.

<div align="center">
  <img src="assets/ocseo/worked_example.png" width="92%" alt="Two bar charts of p and q-hat-plus for two actions. Left: success depends on the less likely action, q-hat-plus spreads out, C = +0.1276, raise entropy. Right: success depends on the likely action, q-hat-plus sharpens, C = -0.0758, lower entropy."/>
</div>

*The proposal's §5.1 example, computed with the repo's own kernel. Same policy $p=(0.7,\,0.3)$ in
both panels. When success depends on the less likely action, the success context spreads probability
out, so $C>0$ and entropy should rise. When success depends on the likely action, it sharpens, so
$C<0$ and entropy should fall.*

### The regularizer

$$\mathcal{L} \;=\; \mathcal{L}_{\text{GRPO}} \;-\; \lambda\, \big\langle\, I_t\, d_t\, H_\theta(\cdot \mid h_t) \,\big\rangle_+,
\qquad d_t = \tanh(C_t/\tau),$$

- **Selective (P0 mask).** $I_t = \mathbb{1}\big[\hat q^+_t(y_t) > \text{mean}_s\, \hat q^+_s(y_s)\big]$
  keeps the tokens the success context endorses more than average along the trajectory.
- **Frozen targets, live entropy.** $I_t$, $C_t$, $d_t$ and $\tau$ are computed once from
  $\pi_{\text{old}}$ under `no_grad`. Only $H_\theta$, the current entropy, carries gradient.
- **Scale from the tail.** $\tau$ is the 90th percentile of $|C_t|$ over the batch. Strong-signal
  tokens get $|d_t| \approx 0.76$, and noise-level $C_t$ gets $d_t \approx 0$.
- **Safe by construction.** Failed rollouts, truncated success contexts and non-finite scores
  contribute nothing. With $\lambda = 0$ the update equals GRPO's (checked by
  `test_zero_strength_reproduces_baseline_update`).

### One training step

```mermaid
flowchart LR
    A["Prompt + G=8 rollouts<br/>from π_old"] --> B["Verifier reward<br/>GRPO advantages"]
    A --> C["Scoring pass (no_grad)<br/>p_t: ordinary prompt<br/>q̂⁺_t: success-context prompt"]
    C --> D["Per token, vocab-chunked:<br/>P0 mask I_t · alignment C_t<br/>d_t = tanh(C_t / τ)"]
    D --> E["Frozen weights<br/>w_t = −λ · I_t · d_t"]
    B --> F["Loss = L_GRPO + Σ w_t · H_θ,t / N₊"]
    E --> F
    F --> G["Optimizer step"]
```

The success context for the primary setup is the dataset's verified reasoning and answer, the same
privileged text RLCSD uses. For datasets without one, a verified successful sibling rollout is used.

## Experiment design

**Primary setup** (chosen over the OPPO-paper setup and the proposal's original protocol in an RL-expert review):
Qwen3-1.7B (thinking mode) trained on DeepMath difficulty 5–7, evaluated on AMC23, AIME24 and AIME25
with mean@12. Settings follow the RLCSD paper's GRPO setup (lr 1e-6, G = 8, KL 1e-3) except that training
sampling is untruncated (top-p 1, top-k off). That matches the full-softmax quantities $p_t$, $H_t$
and $C_t$ to the actual rollout distribution. A secondary suite uses Qwen2.5-Math-1.5B on
DAPO-Math-17k.

| Arm | What it tests |
|---|---|
| `grpo` | baseline: the zero-strength gate, identical to GRPO |
| `global_entropy` | classic entropy bonus on every token |
| `p0`, `random`, `kl` | selective entropy with the P0 mask, a count-matched random mask, a KL-selected mask |
| **`da_masked`** | **the method:** P0 mask × direction $d_t$ |
| `da_all` | direction without the mask |
| `da_masked_hard`, `da_masked_deadzone` | hard sign, sign with a dead zone around $C=0$ |
| `da_hybrid` | P0 with only the rule on selected tokens changed: isolates the direction |
| `da_masked_fixed_teacher` | success context scored by the frozen initial model |
| `da_masked_flip`, `da_masked_signshuffle` | **falsification:** reversed or randomly permuted signs of $C_t$ |
| `rlcsd` | the published same-context baseline |

Every arm shares one base config, generated by `scripts/make_ocseo_configs.py` and checked by tests.
The full mapping from each part of the proposal to code and tests is in the
[change report](docs/ocseo/OCSEO_changes_report.pdf).

## Status and first measurements

**Done:** implementation, 60 CPU tests (including a real veRL `update_policy` step on a tiny model),
and a 20-step smoke run of `grpo` and `da_masked` on one A100 (8 prompts × 8 rollouts per step).

| Smoke run, 20 steps | `grpo` | `da_masked` |
|---|---|---|
| Time per step | 247 s | 309 s (+25%: scoring pass ≈ 58 s, entropy backward) |
| Peak GPU memory | 67.0 GB | 64.9 GB |
| Scoring-pass parity with veRL's log-probs | – | mean \|Δ log p\| ≈ 4e-4 |
| Abstained / truncated success contexts | – | 0% / 0% |

These are engineering checks. At 20 steps and the small initial λ, the two arms are indistinguishable
in reward and entropy, as expected. **The run says nothing yet about whether the method helps.**
What it did reveal is the scale of $C_t$:

<div align="center">
  <img src="assets/ocseo/smoke_abs_c.png" width="92%" alt="Line chart on a log scale over 20 training steps: the 90th percentile of |C| stays between 0.063 and 0.079, while the median jumps between 2e-8 and 7e-5."/>
</div>

*$|C_t|$ over successful tokens, per step, from the smoke run. The median swings over three orders of
magnitude, while the 90th percentile is steady. Setting $\tau$ to the median made $d_t$ a noisy sign,
so $\tau$ is now the per-batch 90th percentile.*

**λ calibration (done).** `da_masked` ran 20 steps at λ = 0.03 and λ = 0.1 on the same prompts as
`grpo`. Neither changed entropy or reward measurably (entropy difference under 0.001, reward
difference under 0.002), and λ = 0.1 raised the gradient norm by 6% with no ill effect. Twenty
steps at learning rate 1e-6 are too short to separate "works slowly" from "does not work", so the
pilot uses the stronger **λ = 0.3**.

**Running now (single A100):** `grpo`, then `da_masked` (λ = 0.3), 200 steps each with seed 1.
Both evaluate on AMC23/AIME24/AIME25 (mean@12) every 50 steps and save a checkpoint every 50 steps.
After each run only its best-evaluated checkpoint is kept. A guard stops `da_masked` early if its
entropy exceeds 2× `grpo`'s over 10 steps or its reward lags `grpo`'s by more than 0.15 over 20
steps. A one-seed result is a go/no-go signal for the multi-seed study, not a final claim.

## Quick start

```bash
# 1. GPU environment (A100, CUDA 12.x driver, Python 3.10)
uv venv --python 3.10 ~/envs/ocseo
VIRTUAL_ENV=~/envs/ocseo uv pip install -r requirements-ocseo-gpu.txt   # flash-attn last, --no-build-isolation
export PATH=~/envs/ocseo/bin:$PATH

# 2. Data: DeepMath L5-7 (train), AMC23+AIME24+AIME25 (eval), MATH-500 eval sets
python scripts/download_data.py --dataset deepmath_filtered_level5_7 --split train
python scripts/download_data.py --dataset amc23+aime24+aime25 --split val
python scripts/prepare_ocseo_data.py --skip-dapo

# 3a. Single-GPU pilot (GPU 0): calibration -> grpo 200 -> da_masked 200
tmux new -s ocseo-pilot 'bash scripts/run_ocseo_1gpu_pilot_queue.sh'

# 3b. Full suite (6 A100s), one arm at a time
bash scripts/math_deepmath_ocseo/run_qwen3_1_7b_da_masked.sh

# Tests (CPU) and config regeneration
CUDA_VISIBLE_DEVICES= PYTHONPATH=.:third_party/verl python -m pytest tests/ocseo -q
python scripts/make_ocseo_configs.py
```

`requirements-ocseo-gpu.txt` pins a known-good set: vLLM 0.10.1.1, torch 2.7.1, transformers 4.57.6.

## Where the code is

```
src/ocseo/core.py          scores (P0, KL, C_t, entropy), masks, direction, weights: framework-neutral
src/ocseo/actor.py         settings, frozen targets, tau rule, DDP-correct denominator, metrics
src/ocseo/contexts.py      success contexts for the sibling-rollout variant
src/self_distill_main.py   success-context routing for loss_mode=ocseo
third_party/verl/.../dp_actor.py   frozen scoring pass + auxiliary loss inside veRL's FSDP actor
scripts/make_ocseo_configs.py      all arm configs and run scripts (6-GPU suites, 1-GPU pilot)
scripts/run_ocseo_1gpu_pilot_queue.sh  the single-GPU pilot queue
tests/ocseo/               CPU tests, incl. end-to-end update_policy on a tiny Qwen2
docs/ocseo/                change report (PDF) and its generator; README figure script
```

Training logs include `ocseo/selected_frac`, `ocseo/tau`, `ocseo/abs_alignment_p50` / `_p90`,
`ocseo/weight_mass`, the d > 0 / d < 0 entropy split `ocseo/entropy_dpos_mean` /
`_dneg_mean`, and `ocseo/score_time_s`.

## Built on RLCSD and veRL

This repository is a fork of [RLCSD](https://arxiv.org/abs/2606.11709) (Reinforcement Learning with
Contrastive On-Policy Self-Distillation). DA-OCSEO reuses its veRL-based training stack, its DeepMath
data and its privileged-context machinery, and keeps every RLCSD method runnable. The original README,
with RLCSD's method, results and citation, is in [docs/RLCSD_README.md](docs/RLCSD_README.md). The
training framework is [veRL](https://github.com/volcengine/verl).

DA-OCSEO is the work of [md-fahim](https://github.com/md-fahim).
