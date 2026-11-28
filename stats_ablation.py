import numpy as np, json
from scipy.stats import wilcoxon
from evaluate import evaluate, drl_factory
S = list(range(8)); K = ["hof_per_min", "thr_mbps", "pp_ratio", "interruption_ms_per_s"]
cache = {}
def ps(tag, sp):
    if (tag, sp) in cache: return cache[(tag, sp)]
    rows = []
    for ms in [0, 1, 2]: rows += evaluate(drl_factory(tag, ms), S, [sp], drl=True)
    d = {}
    for r in rows: d.setdefault(r["seed"], []).append([r[k] for k in K])
    cache[(tag, sp)] = np.array([np.mean(d[s], 0) for s in S]); return cache[(tag, sp)]
out = {}
for sp in [60, 120]:
    a = ps("UAP-DRL", sp)
    for tag in ["wo_prediction", "wo_anchoring", "wo_reservation", "wo_uncertainty", "wo_Lagrangian"]:
        b = ps(tag, sp); out[f"{tag}@{sp}"] = {}
        for i, k in enumerate(K):
            try: p = wilcoxon(a[:, i], b[:, i]).pvalue
            except ValueError: p = 1.0
            out[f"{tag}@{sp}"][k] = p
        print(sp, tag, " ".join(f"{k[:5]}={out[f'{tag}@{sp}'][k]:.4f}" for k in K))
json.dump(out, open("results/stats_ablation.json", "w"), indent=1)
