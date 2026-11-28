import json, numpy as np
from scipy.stats import wilcoxon
from evaluate import evaluate, make_baseline, by_speed, drl_factory, SEEDS, SPEEDS
rows = evaluate(lambda e: make_baseline("Pred-CHO", e), SEEDS, SPEEDS)
r = json.load(open("results/main.json")); r["Pred-CHO"] = by_speed(rows)
json.dump(r, open("results/main.json", "w"), indent=1)
for sp, x in r["Pred-CHO"].items():
    print("Pred-CHO", sp, " ".join(f"{k[:6]}={x[k][0]:.3f}±{x[k][1]:.3f}" for k in ["thr_mbps","hof_per_min","pp_ratio","interruption_ms_per_s","ho_latency_ms","res_overhead"]))
# paired tests vs PHR-DRL (3 seeds averaged per deployment)
K = ["hof_per_min", "thr_mbps", "pp_ratio", "interruption_ms_per_s"]; out = {}
for sp in [60, 120]:
    u = []
    for ms in [0, 1, 2]: u += evaluate(drl_factory("UAP-DRL", ms), SEEDS, [sp], drl=True)
    pc = [x for x in rows if x["speed"] == sp]
    for k in K:
        a = np.array([np.mean([x[k] for x in u if x["seed"] == s]) for s in SEEDS])
        b = np.array([np.mean([x[k] for x in pc if x["seed"] == s]) for s in SEEDS])
        try: p = wilcoxon(a, b).pvalue
        except ValueError: p = 1.0
        out[f"{sp}_{k}"] = p; print(sp, k, round(a.mean(), 3), round(b.mean(), 3), "p=", round(p, 4))
json.dump(out, open("results/stats_predcho.json", "w"), indent=1)
