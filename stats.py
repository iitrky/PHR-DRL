"""Paired Wilcoxon signed-rank tests: UAP-DRL vs each baseline, per deployment seed (same 8 deployments)."""
import json, numpy as np
from scipy.stats import wilcoxon
from evaluate import evaluate, drl_factory, make_baseline
import sys
sp = int(sys.argv[1]) if len(sys.argv) > 1 else 60
SEEDS = list(range(8))
def per_seed(rows, key):
    d = {}
    for r in rows: d.setdefault(r["seed"], []).append(r[key])
    return np.array([np.mean(d[s]) for s in SEEDS])
uap = []
for ms in [0, 1, 2]: uap += evaluate(drl_factory("UAP-DRL", ms), SEEDS, [sp], drl=True)
out = {}
for b in ["A3", "A3-MRO", "CHO", "Reactive-DDQN"]:
    if b == "Reactive-DDQN":
        rows = []
        for ms in [0, 1, 2]: rows += evaluate(drl_factory(b, ms), SEEDS, [sp], drl=True)
    else:
        rows = evaluate(lambda e, b=b: make_baseline(b, e), SEEDS, [sp])
    out[b] = {}
    for k in ["hof_per_min", "thr_mbps", "pp_ratio", "interruption_ms_per_s"]:
        a, c = per_seed(uap, k), per_seed(rows, k)
        try: p = wilcoxon(a, c).pvalue
        except ValueError: p = 1.0
        out[b][k] = (float(a.mean()), float(c.mean()), float(p))
        print(sp, b, k, f"UAP={a.mean():.3f} base={c.mean():.3f} p={p:.4f}")
json.dump(out, open(f"results/stats_{sp}.json", "w"), indent=1)
