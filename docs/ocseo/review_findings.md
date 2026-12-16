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
