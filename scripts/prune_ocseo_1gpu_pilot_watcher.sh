#!/usr/bin/env bash
# Companion to run_ocseo_1gpu_pilot_queue.sh (run it in a second tmux window): when each
# 200-step pilot run finishes successfully, keep only its best-evaluated checkpoint
# (pooled mean@12 on AMC23+AIME24+AIME25) and delete the others. A failed run keeps everything.
set -u
cd "$(dirname "$0")/.."
export PATH="${OCSEO_ENV:-$HOME/envs/ocseo}/bin:$PATH"
LOGS=outputs/math_deepmath_ocseo_1gpu_pilot/logs
for name in pilot_grpo pilot_da_masked; do
    log="$LOGS/$name.log"
    until [ -f "$log" ] && grep -q "=== $name exit" "$log"; do sleep 120; done
    if grep -q "=== $name exit 0 ===" "$log"; then
        python scripts/prune_checkpoints.py --log "$log" --name "$name"
    else
        echo "[prune] $name did not exit 0; keeping all its checkpoints"
    fi
done
echo "[prune] $(date '+%F %T') watcher done"
