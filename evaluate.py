"""Evaluation campaign. python evaluate.py <experiment>
Experiments: main | ablation | robust_pos | robust_map | ood_density | ood_load
All runs: 30 s episodes, held-out deployment seeds (5000+), greedy policies."""
import sys, json, pickle, copy
import numpy as np
from run import evaluate, make_baseline

SEEDS = list(range(8))
SPEEDS = [3, 30, 60, 120]


def load(tag, seed=0):
    ag = pickle.load(open(f"models/{tag}_s{seed}.pkl", "rb"))
    ag.train_mode = False
    return ag


def drl_factory(tag, seed=0, **over):
    ag = load(tag, seed)
    for k, v in over.items():
        setattr(ag, k, v)
    return lambda env: ag


def agg(rows):
    keys = [k for k in rows[0] if k not in ("speed", "seed")]
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], float)
        out[k] = (float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v))))
    return out


def by_speed(rows):
    return {sp: agg([r for r in rows if r["speed"] == sp]) for sp in sorted({r["speed"] for r in rows})}


if __name__ == "__main__":
    exp = sys.argv[1]
    seeds_models = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
    res = {}
    if exp == "main":
        for b in ["A3", "A3-MRO", "CHO"]:
            res[b] = by_speed(evaluate(lambda e, b=b: make_baseline(b, e), SEEDS, SPEEDS))
        for tag in ["Reactive-DDQN", "UAP-DRL"]:
            rows = []
            for ms in seeds_models:
                rows += evaluate(drl_factory(tag, ms), SEEDS, SPEEDS, drl=True)
            res[tag] = by_speed(rows)
    elif exp == "ablation":
        for tag in ["UAP-DRL", "wo_prediction", "wo_reservation", "wo_uncertainty", "wo_Lagrangian", "wo_anchoring"]:
            rows = []
            for ms in seeds_models:
                rows += evaluate(drl_factory(tag, ms), SEEDS, [60, 120], drl=True)
            res[tag] = by_speed(rows)
    elif exp == "robust_pos":
        for pn in [3.0, 10.0, 20.0]:
            res[f"CHO@{pn}"] = by_speed(evaluate(lambda e: make_baseline("CHO", e), SEEDS, [60], pos_noise=pn))
            for tag in ["UAP-DRL", "wo_uncertainty"]:
                rows = []
                for ms in seeds_models:
                    rows += evaluate(drl_factory(tag, ms), SEEDS, [60], drl=True, pos_noise=pn)
                res[f"{tag}@{pn}"] = by_speed(rows)
    elif exp == "robust_map":
        for me in [0.0, 3.0, 6.0, 9.0]:
            for tag in ["UAP-DRL", "wo_uncertainty", "wo_anchoring"]:
                rows = []
                for ms in seeds_models:
                    rows += evaluate(drl_factory(tag, ms, map_err_db=me), SEEDS, [60], drl=True)
                res[f"{tag}@{me}"] = by_speed(rows)
    elif exp == "ood_density":
        for nc in [25, 40, 60]:
            for b in ["A3", "CHO"]:
                res[f"{b}@{nc}"] = by_speed(evaluate(lambda e, b=b: make_baseline(b, e), SEEDS, [60], n_cells=nc))
            for tag in ["Reactive-DDQN", "UAP-DRL"]:
                rows = []
                for ms in seeds_models:
                    rows += evaluate(drl_factory(tag, ms), SEEDS, [60], drl=True, n_cells=nc)
                res[f"{tag}@{nc}"] = by_speed(rows)
    elif exp == "ood_load":
        for bl in [(0.2, 0.7), (0.5, 0.9)]:
            k = f"{bl[0]}-{bl[1]}"
            for b in ["A3", "CHO"]:
                res[f"{b}@{k}"] = by_speed(evaluate(lambda e, b=b: make_baseline(b, e), SEEDS, [60], bg_load=bl))
            for tag in ["Reactive-DDQN", "UAP-DRL"]:
                rows = []
                for ms in seeds_models:
                    rows += evaluate(drl_factory(tag, ms), SEEDS, [60], drl=True, bg_load=bl)
                res[f"{tag}@{k}"] = by_speed(rows)
    json.dump(res, open(f"results/{exp}.json", "w"), indent=1)
    print("done", exp)
