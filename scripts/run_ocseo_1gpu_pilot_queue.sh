#!/usr/bin/env bash
# Single-A100 DA-OCSEO pilot queue (GPU 0), run inside tmux:
#   1. lambda calibration: da_masked at 0.03 and 0.1, 20 steps each (no eval, no checkpoints)
#   2. grpo baseline, 200 steps, eval + checkpoint every 50 (scoring pass at zero strength)
#   3. da_masked, 200 steps, same — waits until its config exists, i.e. until lambda has been
#      chosen from step 1 (set PILOT_LAMBDA in scripts/make_ocseo_configs.py and regenerate).
# Each run logs to outputs/math_deepmath_ocseo_1gpu_pilot/logs/<name>.log; a run that already
# logged "=== <name> exit 0 ===" is skipped, so the queue can be restarted safely.
set -u
cd "$(dirname "$0")/.."
export PATH="${OCSEO_ENV:-$HOME/envs/ocseo}/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LOGS=outputs/math_deepmath_ocseo_1gpu_pilot/logs
mkdir -p "$LOGS"

run() {  # run <name> <script>
    local name="$1" script="$2" log="$LOGS/$1.log"
    if [ -f "$log" ] && grep -q "=== $name exit 0 ===" "$log"; then
        echo "[queue] $name already done, skipping"; return 0
    fi
    echo "[queue] $(date '+%F %T') start $name"
    bash "$script" 2>&1 | tee "$log"
    local rc=${PIPESTATUS[0]}
    echo "=== $name exit $rc ===" | tee -a "$log"
    echo "[queue] $(date '+%F %T') end $name (exit $rc)"
    return 0
}

C=scripts/math_deepmath_ocseo_1gpu_calib
P=scripts/math_deepmath_ocseo_1gpu_pilot
run calib_da_masked_lam3e-2 $C/run_qwen3_1_7b_da_masked_lam3e-2.sh
run calib_da_masked_lam1e-1 $C/run_qwen3_1_7b_da_masked_lam1e-1.sh
run pilot_grpo $P/run_qwen3_1_7b_grpo.sh
until [ -f configs/math_deepmath_ocseo_1gpu_pilot/qwen3_1_7b_da_masked.yaml ] && [ -f $P/run_qwen3_1_7b_da_masked.sh ]; do
    echo "[queue] $(date '+%F %T') waiting for the da_masked pilot config (lambda not chosen yet)"
    sleep 300
done
run pilot_da_masked $P/run_qwen3_1_7b_da_masked.sh
echo "[queue] $(date '+%F %T') all runs finished"
