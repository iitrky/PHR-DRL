import json, numpy as np
from scipy.stats import wilcoxon
from evaluate import evaluate, by_speed, drl_factory, SEEDS, SPEEDS
tag = "PHR-DRL_(learned_forecaster)"
rows = []
for ms in [0, 1, 2]: rows += evaluate(drl_factory(tag, ms), SEEDS, SPEEDS, drl=True)
r = json.load(open("results/main.json")); r["PHR-DRL-learned"] = by_speed(rows)
json.dump(r, open("results/main.json", "w"), indent=1)
for sp, x in r["PHR-DRL-learned"].items():
    print("learned", sp, " ".join(f"{k[:6]}={x[k][0]:.3f}±{x[k][1]:.3f}" for k in ["thr_mbps","hof_per_min","pp_ratio","interruption_ms_per_s","ho_latency_ms","res_overhead"]))
# paired tests vs anchored PHR-DRL, exact map and 6 dB map error
K = ["hof_per_min", "thr_mbps", "pp_ratio", "interruption_ms_per_s"]; out = {}
for sp, me in [(60, 0.0), (120, 0.0), (60, 6.0), (60, 9.0)]:
    u = []
    for ms in [0, 1, 2]: u += evaluate(drl_factory("UAP-DRL", ms, map_err_db=me), SEEDS, [sp], drl=True)
    l = [x for x in rows if x["speed"] == sp]
    for k in K:
        a = np.array([np.mean([x[k] for x in u if x["seed"] == s]) for s in SEEDS])
        b = np.array([np.mean([x[k] for x in l if x["seed"] == s]) for s in SEEDS])
        try: p = wilcoxon(a, b).pvalue
        except ValueError: p = 1.0
        out[f"{sp}_{me}_{k}"] = (float(a.mean()), float(b.mean()), float(p))
        print(sp, me, k, "anchored", round(a.mean(), 3), "learned", round(b.mean(), 3), "p=", round(p, 4))
json.dump(out, open("results/stats_learned.json", "w"), indent=1)
