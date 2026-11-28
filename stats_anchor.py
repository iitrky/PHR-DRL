import numpy as np, json
from scipy.stats import wilcoxon
from evaluate import evaluate, drl_factory
S = list(range(8))
def ps(tag, sp, me=0.0):
    rows = []
    for ms in [0, 1, 2]:
        rows += evaluate(drl_factory(tag, ms, map_err_db=me), S, [sp], drl=True)
    d = {}
    for r in rows: d.setdefault(r["seed"], []).append((r["hof_per_min"], r["thr_mbps"]))
    return np.array([np.mean(d[s], 0) for s in S])
out = {}
for sp, me in [(60, 0.0), (120, 0.0), (60, 6.0)]:
    a, b = ps("UAP-DRL", sp, me), ps("wo_anchoring", sp, me)
    for i, k in enumerate(["hof", "thr"]):
        try: p = wilcoxon(a[:, i], b[:, i]).pvalue
        except ValueError: p = 1.0
        print(sp, me, k, round(a[:, i].mean(), 3), round(b[:, i].mean(), 3), round(p, 4))
        out[f"{sp}_{me}_{k}"] = p
json.dump(out, open("results/stats_anchor.json", "w"))
