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
