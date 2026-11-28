import json, numpy as np
from scipy.stats import wilcoxon
from evaluate import evaluate, by_speed, drl_factory, make_baseline, SEEDS, SPEEDS
tag = "PHR-DRL-C"
rows = []
for ms in [0, 1, 2]: rows += evaluate(drl_factory(tag, ms), SEEDS, SPEEDS, drl=True)
r = json.load(open("results/main.json")); r["PHR-DRL-C"] = by_speed(rows)
json.dump(r, open("results/main.json", "w"), indent=1)
for sp, x in r["PHR-DRL-C"].items():
    print("C", sp, " ".join(f"{k[:6]}={x[k][0]:.3f}±{x[k][1]:.3f}" for k in ["thr_mbps","hof_per_min","pp_ratio","interruption_ms_per_s","ho_latency_ms","res_overhead","ho_rate"]), flush=True)
K = ["hof_per_min", "thr_mbps", "pp_ratio", "interruption_ms_per_s"]; out = {}
for sp in SPEEDS:
    c = [x for x in rows if x["speed"] == sp]
    refs = {"Pred-CHO": evaluate(lambda e: make_baseline("Pred-CHO", e), SEEDS, [sp]),
            "CHO": evaluate(lambda e: make_baseline("CHO", e), SEEDS, [sp]),
            "A3-MRO": evaluate(lambda e: make_baseline("A3-MRO", e), SEEDS, [sp]), "PHR-DRL": []}
    for ms in [0, 1, 2]: refs["PHR-DRL"] += evaluate(drl_factory("UAP-DRL", ms), SEEDS, [sp], drl=True)
    for name, ref in refs.items():
        for k in K:
            a = np.array([np.mean([x[k] for x in c if x["seed"] == s]) for s in SEEDS])
            b = np.array([np.mean([x[k] for x in ref if x["seed"] == s]) for s in SEEDS])
            try: p = wilcoxon(a, b).pvalue
            except ValueError: p = 1.0
            out[f"{sp}_{name}_{k}"] = (float(a.mean()), float(b.mean()), float(p))
            print(sp, "C vs", name, k, round(a.mean(), 3), round(b.mean(), 3), "p=", round(p, 4), flush=True)
json.dump(out, open("results/stats_cfg.json", "w"), indent=1)
