"""Tune Pred-CHO (HOM, TTT) on TRAINING deployments (seeds 1000-1007), mixed speeds.
Criterion declared in advance: lowest HOF rate; ties (within 0.01/min) broken by throughput."""
import json, itertools, numpy as np
from udn_env import UDNEnv, Config
from agents import PredCHOPolicy
from run import run_episode
res = []
grid = [(h, t, None) for h, t in itertools.product([5.0, 6.0], [0.16, 0.32])] + [(h, t, 0.0) for h, t in itertools.product([2.0, 3.0, 4.0], [0.04, 0.08, 0.16])]
for hom, ttt, guard in grid:
    rows = [run_episode(UDNEnv(Config(), seed=1000 + s), PredCHOPolicy(None, hom, ttt) if False else None, 0) for s in []]
    rows = []
    for s in range(8):
        env = UDNEnv(Config(), seed=1000 + s)
        env.reset()
        rows.append(run_episode(env, PredCHOPolicy(env, hom=hom, ttt=ttt, guard=guard), 20.0))
    m = {k: float(np.mean([r[k] for r in rows])) for k in ["hof_per_min", "thr_mbps", "pp_ratio", "interruption_ms_per_s"]}
    res.append(dict(hom=hom, ttt=ttt, guard=guard, **m)); print(hom, ttt, guard, {k: round(v, 3) for k, v in m.items()}, flush=True)
json.dump(res, open("results/predcho_tuning2.json", "w"), indent=1)
