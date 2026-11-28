#!/usr/bin/env bash
# Regenerate every result file, table and figure of the paper from the models in models/.
# The order matters: `evaluate.py main` rewrites results/main.json and later scripts add rows to it.
# Total about 5-8 CPU-hours on one core.
# Usage:  bash scripts/reproduce_results.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
mkdir -p logs/evaluation
run() { echo ">> $*"; python -u "$@" 2>&1 | tee "logs/evaluation/$(echo "$*" | tr ' /,' '___').log"; }

# Table 5 / Fig. 4: main comparison at 3, 30, 60, 120 km/h (8 test deployments)
run evaluate.py main 0,1,2          # A3, A3-MRO, CHO, Reactive-DDQN, PHR-DRL
run eval_predcho.py                 # Pred-CHO (tuned setting from tune_predcho.py)
run eval_learned.py                 # PHR-DRL (learned forecaster)
run eval_lowint.py                  # PHR-DRL (interruption-weighted)
run eval_cfg.py                     # PHR-DRL-C w/o ping-pong control
run eval_c2.py main                 # PHR-DRL-C (proposed) and PHR-DRL-C-F
run stats.py 60; run stats.py 120   # paired Wilcoxon tests quoted in Section 6.1

# Table 6: ablation of the end-to-end PHR-DRL
run evaluate.py ablation 0,1,2; run stats_ablation.py; run stats_anchor.py
# Fig. 6 and Table 7: robustness and out-of-distribution tests of PHR-DRL
run evaluate.py robust_pos 0,1,2; run evaluate.py robust_map 0,1,2
run evaluate.py ood_density 0,1,2; run evaluate.py ood_load 0,1,2
# Table 8: forecast RMSE (also retrains the learned forecaster)
run learned_forecaster.py
# Pred-CHO tuning grid on training deployments (Section 5.2)
run tune_predcho.py

# Sections 6.7-6.11 (configured design, PHR-DRL-C)
run eval_c2.py sens; run sens_r.py                  # Table 9 + return-margin check on PHR-DRL-C
run eval_c2.py robust; run eval_c2.py robust_r      # Table 10
run eval_c2.py power 3,30,60,120                    # Table 11 (16 deployments, Holm, effect size)
run eval_c2.py ablation                             # Table 12
run eval_c2.py timing                               # Section 6.11

# Figures 1-6
run figs_system.py; run figs_iete.py; run plots.py main; run plots.py conv; run plots.py robust
echo "Done. Results in results/, figures in figs/."
