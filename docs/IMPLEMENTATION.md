# Implementation details

This guide maps every model, equation and algorithm of the paper to the code that implements it.
References are given as `file.py :: Class.method` so they stay valid if line numbers change.
The implementation is pure Python/NumPy, with no deep-learning framework: the Q-networks, the Adam
optimiser and the replay buffer are written out in `agents.py` so that every step can be read and audited.

## 1. Code architecture

```
udn_env.py      UDNEnv      system-level 5G ultra-dense network sandbox (Section 3)
agents.py       KalmanPredictor, RSRPForecaster          mobility tracking and RSRP forecasting (Section 4.1-4.2)
                A3Policy, PredCHOPolicy                   rule-based baselines (Section 5.2)
                MLP, Replay                               NumPy double-DQN building blocks
                UAPDRL                                    PHR-DRL, end-to-end agent (Sections 4.3-4.5)
                CfgDRL                                    PHR-DRL-C without ping-pong control (8 actions)
                CfgDRL2                                   PHR-DRL-C / PHR-DRL-C-F, final design (Sections 4.7-4.8)
learned_forecaster.py                                     map-free MLP forecaster (Section 4.6, Eq. 24)
run.py          run_episode, make_baseline, DRL_VARIANTS, train, evaluate
train_all.py    command-line training of one variant and seed
evaluate.py / eval_*.py / sens_r.py / stats*.py           experiments and statistics (Section 6)
plots.py, figs_system.py                                  Figures 1-6
names.py                                                  paper names <-> code names
```

Control loop (one 20 ms step, `run.py :: run_episode`):

```
policy.act()      # read measurements, update the Kalman filter, forecast, decide: HO / reserve / configure CHO
ev = env.step()   # move UEs, update radio, execute HOs, detect RLF / HOF / ping-pong, compute throughput
policy.record(ev) # DRL agents accumulate the per-UE events used in the reward
```

DRL agents decide every 5 steps (100 ms). The CHO rule of PHR-DRL-C runs every step (20 ms).

## 2. System model (Section 3)

| Paper | What | Code |
| --- | --- | --- |
| Table 3 | All simulation parameters | `udn_env.py :: Config` |
| Sec. 3.2 | Hard-core PPP deployment (min. inter-site distance 35 m) | `UDNEnv._deploy` |
| Eq. (1)-(2) | Gauss-Markov mobility (alpha = 0.85 per s) and position update | `UDNEnv._move` |
| Eq. (3) | 3GPP TR 38.901 UMi path loss (NLOS with LOS floor) | `pathloss_umi_nlos` |
| Eq. (4) | Mean received power with spatially correlated shadowing (6 dB, d_corr = 10 m, 5 m grid) | `UDNEnv._shadow_maps`, `UDNEnv.rsrp_at` |
| Eq. (5) | L1 measurement noise (1.5 dB) and L3 filter, a = 2^(-k/4), k = 4 | `UDNEnv.__init__` (`alpha_l3`), `UDNEnv._update_radio` |
| Eq. (6) | Load-coupled SINR; reserved but idle PRBs do not radiate | `UDNEnv._loads`, `UDNEnv._update_radio` |
| Eq. (7) | Admission load and admission control (rho_adm = 0.95, bypassed for reserved targets) | `UDNEnv._loads`, `UDNEnv.request_ho` |
| Eq. (8) | UE throughput (capped spectral efficiency 7.4 b/s/Hz, efficiency 0.75) | `UDNEnv._update_radio` |
| Eq. (9) | Event A3 trigger with HOM and TTT | `agents.py :: A3Policy.act` |
| Eq. (10) | Radio link failure: T310 = 200 ms below Q_out = -8 dB | `UDNEnv.step` |
| Eq. (11) | HO interruption: 12 ms contention-free (reserved target) or 30 ms + RACH retransmissions | `UDNEnv.step` |
| Sec. 3.4 | MRO failure taxonomy (too early, too late, wrong cell), 300 ms re-establishment | `UDNEnv.step` |
| Eq. (12) | Ping-pong: return to the previous cell within T_PP = 1 s | `UDNEnv.step` |
| Sec. 3.4 | PRB reservation with 1 s lifetime | `UDNEnv.reserve`, `UDNEnv.step` |
| Metrics (Sec. 5.4) | HOF rate, ping-pong ratio, interruption, latency, throughput, reservation overhead | `UDNEnv.summary` |

## 3. Forecasting (Sections 4.1, 4.2 and 4.6)

| Paper | What | Code |
| --- | --- | --- |
| Eq. (16)-(17) | Constant-velocity Kalman filter on noisy positions (3 m) | `KalmanPredictor.update`, `.predict`, `.speed` |
| Eq. (18) | Five sigma points of the predicted position, weights 0.4 / 0.15 x 4 | `RSRPForecaster.forecast` |
| Eq. (19) | Measurement-anchored forecast: current L3 + predicted change from the radio map | `RSRPForecaster.forecast` |
| Eq. (20) | Forecast standard deviation over the sigma points | `RSRPForecaster.forecast` |
| Sec. 6.4 | Radio-map error (spatially correlated, configurable std) | `RSRPForecaster.__init__` (`map_err_db`), `RSRPForecaster._map` |
| Ablation | Absolute (non-anchored) map forecast | `RSRPForecaster(anchor=False)` |
| Eq. (24) | Map-free learned forecaster, MLP 11-64-64-1 on the L3 history | `learned_forecaster.py :: feats`, `collect`, `train`; used in `UAPDRL.state` |
| Table 8 | Forecast RMSE against persistence, anchored and absolute maps | `learned_forecaster.py :: rmse_eval` |

## 4. End-to-end agent PHR-DRL (Sections 3.5, 4.3-4.5)

| Paper | What | Code |
| --- | --- | --- |
| Eq. (13)-(14) | CMDP and Lagrangian | reward in `UAPDRL.act`; multiplier `UAPDRL.lam` |
| Eq. (15) | Projected dual ascent from greedy evaluation episodes (eta = 1, lambda in [1, 20]) | `UAPDRL.end_episode`, called from `run.py :: train` every 5 episodes |
| Eq. (21) | 24-dimensional state: per-cell L3, forecast, uncertainty, load, reservation flag; speed, time since HO, SINR, preparation flag | `UAPDRL.state` |
| Sec. 4.4 | 7 actions: stay, HO to candidate k, reserve at candidate k (K = 3) with action masking | `UAPDRL.act`, `UAPDRL.state` (mask) |
| Eq. (22) | Per-UE reward | `UAPDRL.act` |
| Eq. (23) | Double-DQN target, Huber loss, Adam, soft target update tau = 0.01 | `UAPDRL.learn`, `MLP.backward`, `MLP.copy_from` |
| Sec. 4.4 | Parameter sharing: one network for all UEs | `UAPDRL.__init__` (`self.q`, `self.qt`) |
| Sec. 4.4 | Safety shield (SINR < -5 dB and neighbour 3 dB stronger: immediate HO) | `UAPDRL.shield` |
| Algorithm 1 | Training procedure: 200 episodes x 20 s, new deployment per episode, epsilon 1 to 0.02 | `run.py :: train` |
| Table 4 | Hyperparameters | `UAPDRL.__init__`, `run.py :: train` |

## 5. Proposed PHR-DRL-C (Sections 4.7-4.8)

| Paper | What | Code |
| --- | --- | --- |
| Sec. 4.7 | CHO rule every 20 ms: prepare and reserve the strongest neighbour once it leads by 1 dB for 40 ms | `CfgDRL._rule` |
| Eq. (25) | Execution condition: margin Delta_u for TTT T_u, return margin Delta_ret = 3 dB towards the previous cell within T_PP, current-link guard | `CfgDRL2._rule` (return margin) then `CfgDRL._rule` |
| Sec. 4.7 | Rule input: L3 measurements (PHR-DRL-C, `reactive=True`) or the 0.5 s forecast (PHR-DRL-C-F) | `CfgDRL2.act` |
| Sec. 4.7 | 12 actions: Delta_u in {1, 2, 3, 5} dB x T_u in {40, 160, 320} ms, chosen every 100 ms | `CfgDRL2.HOMS`, `CfgDRL2.TTTS`, `CfgDRL._decide` |
| Eq. (26) | Second multiplier lambda_PP (ping-pong budget 4%, eta = 20, range [0.5, 20]) | `CfgDRL2.end_episode` |
| Proposition 1, Eq. (27) | Ping-pong bound; checked numerically in Table 9 | analysis only; values from `eval_c2.py sens` and Table 8 |
| Sec. 6.10 | Ablation switches | `CfgDRL2(ret_margin=0)`, `CfgDRL2(pp_lagrange=False)`, `use_res=False`, `reactive=True` |

## 6. Baselines (Section 5.2)

| Paper name | Code |
| --- | --- |
| A3 (HOM 3 dB, TTT 160 ms) | `run.py :: make_baseline("A3")` -> `A3Policy` |
| A3-MRO (speed-dependent HOM / TTT) | `make_baseline("A3-MRO")` -> `A3Policy(mro=True)`, `A3Policy._params` |
| CHO (prepare at +1 dB, execute at +3 dB for 80 ms) | `make_baseline("CHO")` -> `A3Policy(cho=True)` |
| Pred-CHO (same forecast, tuned HOM 2 dB, TTT 40 ms, guard) | `make_baseline("Pred-CHO")` -> `PredCHOPolicy`; tuning in `tune_predcho.py` |
| Reactive-DDQN | variant `"Reactive-DDQN"` in `run.py :: DRL_VARIANTS` |

## 7. Statistics (Sections 5.3 and 6.9)

* Every DRL result averages three independently trained policies (seeds 0, 1, 2) over held-out deployments
  (environment seeds 5000-5007, or 5000-5015 in Table 11); confidence intervals are 1.96 x standard error
  (`evaluate.py :: agg`).
* Paired tests use per-deployment means: two-sided Wilcoxon signed-rank (`scipy.stats.wilcoxon`).
* Table 11 adds Holm-Bonferroni correction over the six comparators (`eval_c2.py :: holm`) and the
  matched-pairs rank-biserial effect size (`eval_c2.py :: rank_biserial`).

## 8. Seeds and determinism

| Purpose | Seeds |
| --- | --- |
| Training deployments | 1000-1199 (one per episode) |
| Greedy dual-update episodes | 9000+ |
| Pred-CHO tuning | 1000-1007 (training deployments only) |
| Test deployments | 5000-5007 (Tables 5-10, 12), 5000-5015 (Table 11) |
| Network initialisation and exploration | training seed 0, 1, 2 |

Given a model file and a test seed, evaluation is fully deterministic: `quick_check.py` reproduces the
stored values exactly. Retraining reproduces the results up to floating-point differences between
NumPy/BLAS builds.
