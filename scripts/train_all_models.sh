#!/usr/bin/env bash
# Retrain every DRL model used in the paper (15 variants x 3 seeds = 45 runs, 200 episodes each).
# One run takes 10-20 min on one CPU core; total about 8-15 CPU-hours.
# Run in parallel with JOBS=<n> (default 1). Existing models in models/ are OVERWRITTEN.
# Usage:  bash scripts/train_all_models.sh            or   JOBS=4 bash scripts/train_all_models.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
JOBS=${JOBS:-1}
mkdir -p logs/training

# The map-free learned forecaster (Eq. 24, Table 8) must exist before its DRL variant is trained.
python learned_forecaster.py | tee logs/training/learned_forecaster.log

VARIANTS=(
  "DQN-tuned CHO"                 # PHR-DRL-C (proposed)
  "PHR-DRL-C2"                    # PHR-DRL-C-F
  "PHR-DRL-C"                     # PHR-DRL-C w/o ping-pong control (8 actions)
  "UAP-DRL"                       # PHR-DRL (end-to-end)
  "PHR-DRL (learned forecaster)"
  "PHR-DRL (low interruption)"    # interruption-weighted
  "Reactive-DDQN"
  "w/o prediction" "w/o reservation" "w/o uncertainty" "w/o Lagrangian" "w/o anchoring"
  "C2 w/o return margin" "C2 w/o PP multiplier" "C2 w/o reservation"
)
for v in "${VARIANTS[@]}"; do for s in 0 1 2; do printf '%s\t%s\n' "$v" "$s"; done; done |
  xargs -P "$JOBS" -L 1 -d '\n' bash -c '
    v=$(cut -f1 <<<"$0"); s=$(cut -f2 <<<"$0"); tag=$(tr -d "/ " <<<"$v")
    echo "training $v seed $s"; python -u train_all.py "$v" 200 "$s" > "logs/training/train_${tag}_s${s}.log" 2>&1'
echo "All models trained."
