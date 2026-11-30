# PHR-DRL: Deep Reinforcement Learning Enhanced Proactive Handover and Resource Reservation for Ultra Dense 5G Networks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24671540.svg)](https://doi.org/10.5281/zenodo.24671540)

Reference implementation, simulation sandbox, trained models and raw results for the manuscript

> G. Arul Dalton and S. Marisargunam, "Deep Reinforcement Learning Enhanced Proactive Handover and Resource
> Reservation for Ultra Dense 5G Networks," submitted to Wireless Personal Communication, 2026.

Everything needed to check the paper is in this repository: the 5G ultra-dense network simulator, all
agents and baselines, the 45 trained models, every raw result file, the training and evaluation logs,
and scripts that regenerate each table and figure.

## What the paper proposes

**PHR-DRL-C** keeps the 3GPP conditional handover (CHO) procedure, with early target preparation and
PRB reservation, and lets a constrained double deep Q-network choose, every 100 ms, each user's CHO
execution margin and time-to-trigger. A return margin, motivated by an analytical bound (Proposition 1),
suppresses ping-pong. Two reference designs are included: **PHR-DRL-C-F**, the same agent driven by
0.5 s received-power forecasts, and **PHR-DRL**, an end-to-end agent that issues handover and
reservation commands itself.

Headline results (160 cells/km², three trained policies, sixteen unseen deployments, Holm-corrected
paired Wilcoxon tests; Table 11 of the paper):

| | 60 km/h | 120 km/h |
| --- | --- | --- |
| Handover failures per UE-minute, PHR-DRL-C | **0.001** | **0.016** |
| CHO (3GPP) | 0.213 (p_H = 0.003) | 0.432 (p_H = 0.003) |
| Tuned predictive CHO | 0.038 (p_H = 0.030) | 1.053 (p_H = 0.003) |
| End-to-end PHR-DRL | 0.059 (p_H = 0.006) | 0.187 (p_H = 0.003) |

PHR-DRL-C has about 4% more throughput than CHO. Its cost is 9-21% more interruption time than CHO
between 30 and 120 km/h. Removing the forecast *lowers* failures in the configured design (Table 12).

## Quick start

Requirements: Python 3.10 or newer, NumPy, SciPy, Matplotlib. No GPU and no deep-learning framework.

```bash
git clone https://github.com/iitrky/PHR-DRL.git
cd PHR-DRL
pip install -r requirements.txt
python quick_check.py          # about 30 s: re-runs PHR-DRL-C vs CHO at 60 km/h with the released models
```

Expected output: the freshly computed values next to the stored ones, ending with
`MATCH: results reproduced exactly`. Use `python quick_check.py 120` for another speed.

All commands are run from the repository root.

## Repository structure

```
PHR-DRL/
├── udn_env.py              5G ultra-dense network simulator (mobility, channel, L3, SINR, admission,
│                           RLF/T310, HO preparation/execution, RACH, reservation, MRO, ping-pong)
├── agents.py               Kalman tracker, RSRP forecaster, A3/A3-MRO/CHO/Pred-CHO baselines,
│                           NumPy MLP + replay buffer, PHR-DRL (UAPDRL), PHR-DRL-C (CfgDRL, CfgDRL2)
├── learned_forecaster.py   map-free MLP forecaster (Eq. 24) and forecast-RMSE study (Table 8)
├── run.py                  episode loop, baselines, list of DRL variants, training and evaluation helpers
├── train_all.py            train one variant/seed:  python train_all.py "<variant>" 200 <seed>
├── evaluate.py             main comparison, PHR-DRL ablation, robustness, out-of-distribution tests
├── eval_predcho.py  eval_learned.py  eval_lowint.py  eval_cfg.py   extra rows of Table 5 + tests
├── eval_c2.py              PHR-DRL-C study: main, power (Table 11), ablation, robust, sens, timing
├── sens_r.py               return-margin check on PHR-DRL-C (Section 6.10)
├── tune_predcho.py         Pred-CHO tuning on training deployments
├── stats.py  stats_ablation.py  stats_anchor.py                     paired Wilcoxon tests
├── plots.py  figs_system.py                                         Figures 1-6
├── quick_check.py          5-minute reproducibility check
├── names.py                paper names <-> code names
├── scripts/
│   ├── train_all_models.sh     retrain all 45 models
│   └── reproduce_results.sh    regenerate every result, table and figure
├── models/                 45 trained policies (<tag>_s<seed>.pkl), training curves (*_hist.json),
│                           learned_forecaster.pkl
├── results/                raw results (mean, 95% CI half-width) and test statistics, JSON
├── figs/                   Figures 1-6 as in the paper
├── logs/                   training and evaluation logs of the released runs
└── docs/IMPLEMENTATION.md  equation-by-equation map from the paper to the code
```

## Paper names and code names

Several methods were renamed while the paper was written. Model files and result keys kept their
original names so that each released number traces back to the run that produced it.
`names.py` holds the same mapping in code.

| Name in the paper | Model files (`models/`) | Variant for `train_all.py` | Key in `results/main.json` | Class |
| --- | --- | --- | --- | --- |
| **PHR-DRL-C (proposed)** | `DQN-tuned_CHO_s*.pkl` | `"DQN-tuned CHO"` | `DQN-tuned CHO` | `CfgDRL2(reactive=True)` |
| PHR-DRL-C-F (forecast input) | `PHR-DRL-C2_s*.pkl` | `"PHR-DRL-C2"` | `PHR-DRL-C2` | `CfgDRL2` |
| PHR-DRL-C w/o ping-pong control | `PHR-DRL-C_s*.pkl` | `"PHR-DRL-C"` | `PHR-DRL-C` | `CfgDRL` |
| PHR-DRL (end-to-end) | `UAP-DRL_s*.pkl` | `"UAP-DRL"` | `UAP-DRL` | `UAPDRL` |
| PHR-DRL (learned forecaster) | `PHR-DRL_(learned_forecaster)_s*.pkl` | `"PHR-DRL (learned forecaster)"` | `PHR-DRL-learned` | `UAPDRL` |
| PHR-DRL (interruption-weighted) | `PHR-DRL_(low_interruption)_s*.pkl` | `"PHR-DRL (low interruption)"` | `PHR-DRL-lowint` | `UAPDRL` |
| Reactive-DDQN | `Reactive-DDQN_s*.pkl` | `"Reactive-DDQN"` | `Reactive-DDQN` | `UAPDRL` |
| PHR-DRL ablations (Table 6) | `wo_prediction`, `wo_reservation`, `wo_uncertainty`, `wo_Lagrangian`, `wo_anchoring` | `"w/o prediction"`, ... | `results/ablation.json` | `UAPDRL` |
| PHR-DRL-C-F ablations (Table 12) | `C2_wo_return_margin`, `C2_wo_PP_multiplier`, `C2_wo_reservation` | `"C2 w/o return margin"`, ... | `results/ablation_c2.json` | `CfgDRL2` |
| A3, A3-MRO, CHO, Pred-CHO | rule-based, no model | — | same names | `A3Policy`, `PredCHOPolicy` |

## Reproducing the paper

`bash scripts/reproduce_results.sh` regenerates everything from the released models (about 5-8
CPU-hours). Individual items:

| Paper item | Command | Output |
| --- | --- | --- |
| Fig. 1 (scenario) | `python figs_system.py` | `figs/Fig1_scenario.png` |
| Fig. 2-3 (timing, PHR-DRL-C architecture; IETE version) | `python figs_iete.py` | `figs/Fig2_timing.png`, `figs/Fig3_architecture.png` |
| Table 5, Fig. 4 (main comparison) | `python evaluate.py main 0,1,2`, then `eval_predcho.py`, `eval_learned.py`, `eval_lowint.py`, `eval_cfg.py`, `eval_c2.py main`, then `python plots.py main` | `results/main.json`, `figs/Fig4_main_comparison.png` |
| Significance tests in Section 6.1 | `python stats.py 60`, `python stats.py 120`, and the `eval_*.py` scripts above | `results/stats_*.json` |
| Fig. 5 (convergence) | `python plots.py conv` | `figs/Fig5_convergence.png` |
| Table 6 (PHR-DRL ablation) | `python evaluate.py ablation 0,1,2`, `stats_ablation.py`, `stats_anchor.py` | `results/ablation.json`, `results/stats_ablation.json` |
| Fig. 6 (robustness) | `python evaluate.py robust_pos 0,1,2`, `... robust_map 0,1,2`, `python plots.py robust` | `results/robust_*.json` |
| Table 7 (out-of-distribution) | `python evaluate.py ood_density 0,1,2`, `... ood_load 0,1,2` | `results/ood_*.json` |
| Table 8 (forecast RMSE) | `python learned_forecaster.py` | `results/forecast_rmse.json` |
| Pred-CHO tuning (Section 5.2) | `python tune_predcho.py` | `results/predcho_tuning2.json` |
| Table 9 (sensitivity) | `python eval_c2.py sens`, `python sens_r.py` | `results/sens_c2.json`, `results/sens_r.json` |
| Table 10 (stress tests) | `python eval_c2.py robust`, `python eval_c2.py robust_r` | `results/robust_c2.json`, `results/robust_r.json` |
| Table 11 (16 deployments, Holm, effect size) | `python eval_c2.py power 3,30,60,120` | `results/power_c2.json` |
| Table 12 (PHR-DRL-C ablation) | `python eval_c2.py ablation` | `results/ablation_c2.json`, `results/stats_ablation_c2.json` |
| Section 6.11 (runtime) | `python eval_c2.py timing` | `results/timing.json` |

Note: `evaluate.py main` rewrites `results/main.json`, and the other scripts add rows to it, so run
them in the order above.

Result files store each metric as `[mean, 95% CI half-width]`. Metric keys: `hof_per_min`
(handover failures per UE-minute), `pp_ratio` (ping-pong ratio), `interruption_ms_per_s`,
`ho_latency_ms`, `thr_mbps`, `res_overhead` (fraction of PRBs reserved), `ho_rate` (per UE-second),
`rlf_per_min`, `outage`.

## Retraining from scratch

```bash
bash scripts/train_all_models.sh            # 45 runs, about 8-15 CPU-hours on one core
JOBS=4 bash scripts/train_all_models.sh     # same, 4 runs in parallel
python train_all.py "DQN-tuned CHO" 200 0   # a single model: PHR-DRL-C, seed 0 (10-20 min)
```

Training overwrites the files in `models/`. Each run writes the policy (`<tag>_s<seed>.pkl`) and its
training curve (`<tag>_s<seed>_hist.json`). Training uses deployments 1000-1199, one per episode, with
mixed speed classes. Evaluation always uses the held-out deployments 5000-5015.

## Simulator at a glance (Table 3 of the paper; `udn_env.py :: Config`)

| Parameter | Value |
| --- | --- |
| Area, cells, density | 500 m x 500 m, 40 small cells (hard-core PPP, min. 35 m), 160 cells/km² |
| UEs, time step | 50 UEs, 20 ms |
| Carrier, bandwidth, PRBs | 3.5 GHz, 20 MHz, 106 PRBs |
| Channel | 3GPP TR 38.901 UMi path loss, correlated shadowing 6 dB / 10 m |
| Measurements | L1 noise 1.5 dB, L3 filter k = 4 |
| RLF | Q_out = -8 dB, Q_in = -6 dB, T310 = 200 ms, re-establishment 300 ms |
| HO | preparation 40 ms; interruption 12 ms contention-free or 30 ms + 20 ms per RACH retry |
| Admission, reservation | admission threshold 0.95, 8 PRBs reserved for 1 s |
| Mobility | Gauss-Markov (alpha = 0.85/s), speed classes 3, 30, 60, 120 km/h; positioning error 3 m |
| Background load | uniform 0.2-0.7 per cell (0.5-0.9 in the stress test) |
| Ping-pong window | 1 s |

`docs/IMPLEMENTATION.md` maps every equation (1)-(27) and Algorithm 1 to the code.

## Determinism and hardware

Evaluation of a released model on a given test deployment is deterministic. `quick_check.py` checks
this against the stored results. Retraining gives the same results up to floating-point differences
between NumPy/BLAS builds. Set `OMP_NUM_THREADS=1` when running several jobs in parallel. The released
results were produced on Linux with Python 3.13, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2, on
CPU only. One PHR-DRL-C decision for 50 UEs takes about 1.3 ms.

## Limitations

The results come from a system-level simulator, not a hardware testbed. Absolute values depend on the
assumptions in Table 3 and should be read comparatively. The radio-map error is synthetic, mobility
has no street constraints, beam-level mmWave effects are not modelled, and the RRC signalling cost of
changing CHO parameters is not counted. See Section 7 of the paper.

## Citation

If you use this code, please cite the paper (details to be updated after publication):

```bibtex
@article{phrdrl2026,
  author  = {G. Arul Dalton and S. Marisargunam},
  title   = {Deep Reinforcement Learning Enhanced Proactive Handover and Resource Reservation for Ultra Dense 5G Networks},
  journal = {Wireless Personal Communication},
  year    = {2026},
  note    = {Under review}
}

@software{phrdrl_code2026,
  author    = {G. Arul Dalton and S. Marisargunam},
  title     = {PHR-DRL: Deep Reinforcement Learning Enhanced Proactive Handover and Resource Reservation for Ultra Dense 5G Networks},
  version   = {V1.4.0},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.24671540},
  url       = {https://doi.org/10.5281/zenodo.24671540}
}
```

## License

MIT; see `LICENSE`.
