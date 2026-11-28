import json, numpy as np
from evaluate import evaluate, drl_factory, by_speed, SEEDS
res = {}
for rm in [0.0, 3.0]:
    for sp in [3, 60]:
        rows = []
        for ms in [0, 1, 2]:
            rows += evaluate(drl_factory("DQN-tuned_CHO", ms, ret_margin=rm), SEEDS, [sp], drl=True)
        x = by_speed(rows)[sp]; res[f"ret@{rm}|{sp}"] = x
        print(rm, sp, {k: round(x[k][0], 3) for k in ["hof_per_min", "pp_ratio", "interruption_ms_per_s", "thr_mbps"]}, flush=True)
json.dump(res, open("results/sens_r.json", "w"), indent=1)
