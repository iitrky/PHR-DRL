"""Evaluation campaign for the final PHR-DRL-C (class CfgDRL2, model tag PHR-DRL-C2).
python eval_c2.py <part>
  main      : PHR-DRL-C2 and DQN-tuned CHO at 3/30/60/120 km/h on the 8 test deployments (Table 5, Fig. 4)
  power     : head-to-head on 16 unseen deployments (5000-5015) against the strongest competitors,
              paired Wilcoxon + Holm-Bonferroni correction + matched-pairs rank-biserial effect size
  ablation  : C2 component ablations at 3/60/120 km/h
  robust    : positioning error, radio-map error, cell density and load (60 km/h)
  sens      : test-time sensitivity to return margin and forecast horizon
  timing    : wall-clock cost of one decision for 50 UEs
"""
import sys, json, time, copy
import numpy as np
from scipy.stats import wilcoxon
from evaluate import evaluate, by_speed, drl_factory, make_baseline, load, SEEDS, SPEEDS

MS = [0, 1, 2]
C2 = "PHR-DRL-C2"


def drl_rows(tag, seeds, speeds, **kw):
    over = {k: kw.pop(k) for k in list(kw) if k in ("map_err_db", "ret_margin", "h")}
    rows = []
    for ms in MS:
        rows += evaluate(drl_factory(tag, ms, **over), seeds, speeds, drl=True, **kw)
    return rows


def per_seed(rows, k, seeds):
    return np.array([np.mean([x[k] for x in rows if x["seed"] == s]) for s in seeds])


def rank_biserial(a, b):
    d = a - b
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = np.argsort(np.argsort(np.abs(d))) + 1.0
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps)
    adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * ps[j]); adj[j] = min(1.0, run)
    return adj


def save(name, obj):
    json.dump(obj, open(f"results/{name}.json", "w"), indent=1)


part = sys.argv[1]

if part == "main":
    r = json.load(open("results/main.json"))
    for tag, key in [(C2, "PHR-DRL-C2"), ("DQN-tuned_CHO", "DQN-tuned CHO")]:
        rows = drl_rows(tag, SEEDS, SPEEDS)
        r[key] = by_speed(rows)
        json.dump(r, open("results/main.json", "w"), indent=1)
        for sp, x in r[key].items():
            print(key, sp, " ".join(f"{k[:6]}={x[k][0]:.3f}±{x[k][1]:.3f}" for k in
                  ["thr_mbps", "hof_per_min", "pp_ratio", "interruption_ms_per_s", "ho_latency_ms", "res_overhead", "ho_rate"]), flush=True)

elif part == "power":
    S16 = list(range(16))
    K = ["hof_per_min", "pp_ratio", "interruption_ms_per_s", "thr_mbps"]
    comps = {"CHO": lambda sp: evaluate(lambda e: make_baseline("CHO", e), S16, [sp]),
             "Pred-CHO": lambda sp: evaluate(lambda e: make_baseline("Pred-CHO", e), S16, [sp]),
             "A3-MRO": lambda sp: evaluate(lambda e: make_baseline("A3-MRO", e), S16, [sp]),
             "PHR-DRL": lambda sp: drl_rows("UAP-DRL", S16, [sp]),
             "PHR-DRL-C (v1)": lambda sp: drl_rows("PHR-DRL-C", S16, [sp]),
             "Forecast-driven C2": lambda sp: drl_rows(C2, S16, [sp])}
    OURS = "DQN-tuned_CHO"   # measurement-driven learned CHO configuration = main proposed method
    speeds = [int(a) for a in sys.argv[2].split(",")] if len(sys.argv) > 2 else SPEEDS
    try:
        out = json.load(open("results/power_c2.json"))
    except FileNotFoundError:
        out = {}
    for sp in speeds:
        mine = drl_rows(OURS, S16, [sp])
        refs = {n: f(sp) for n, f in comps.items()}
        res = {}
        for k in K:
            a = per_seed(mine, k, S16)
            names, ps, rows = [], [], []
            for n, ref in refs.items():
                b = per_seed(ref, k, S16)
                try:
                    p = wilcoxon(a, b).pvalue
                except ValueError:
                    p = 1.0
                names.append(n); ps.append(p)
                rows.append(dict(ours=float(a.mean()), ours_ci=float(1.96 * a.std(ddof=1) / 4),
                                 ref=float(b.mean()), ref_ci=float(1.96 * b.std(ddof=1) / 4),
                                 p=float(p), rb=rank_biserial(a, b)))
            for n, row, pa in zip(names, rows, holm(ps)):
                row["p_holm"] = float(pa)
                res[f"{n}|{k}"] = row
                print(sp, k, n, f"{row['ours']:.3f} vs {row['ref']:.3f}", f"p={row['p']:.2g}",
                      f"p_holm={pa:.2g}", f"rb={row['rb']:+.2f}", flush=True)
        out[str(sp)] = res
        save("power_c2", out)

elif part == "ablation":
    res, st, raw = {}, {}, {}
    tags = [C2, "C2_wo_return_margin", "C2_wo_PP_multiplier", "C2_wo_reservation", "DQN-tuned_CHO"]
    for tag in tags:
        raw[tag] = drl_rows(tag, SEEDS, [3, 60, 120])
        res[tag] = by_speed(raw[tag])
        x = res[tag]
        print(tag, {sp: {k: round(x[sp][k][0], 3) for k in ["hof_per_min", "pp_ratio", "interruption_ms_per_s", "thr_mbps", "res_overhead"]} for sp in x}, flush=True)
        save("ablation_c2", res)
    for tag in tags[1:]:
        for sp in [3, 60, 120]:
            f = [x for x in raw[C2] if x["speed"] == sp]; ab = [x for x in raw[tag] if x["speed"] == sp]
            for k in ["hof_per_min", "pp_ratio", "interruption_ms_per_s", "thr_mbps"]:
                a_, b_ = per_seed(f, k, SEEDS), per_seed(ab, k, SEEDS)
                try:
                    p = wilcoxon(a_, b_).pvalue
                except ValueError:
                    p = 1.0
                st[f"{tag}|{sp}|{k}"] = (float(a_.mean()), float(b_.mean()), float(p))
                print(tag, sp, k, round(a_.mean(), 3), round(b_.mean(), 3), "p=", round(p, 4), flush=True)
    save("stats_ablation_c2", st)

elif part == "robust":
    res = {}
    for pn in [3.0, 10.0, 20.0]:
        res[f"pos@{pn}"] = by_speed(drl_rows(C2, SEEDS, [60], pos_noise=pn))
    for me in [0.0, 3.0, 6.0, 9.0]:
        res[f"map@{me}"] = by_speed(drl_rows(C2, SEEDS, [60], map_err_db=me))
    for nc in [25, 40, 60]:
        res[f"cells@{nc}"] = by_speed(drl_rows(C2, SEEDS, [60], n_cells=nc))
        res[f"Pred-CHO cells@{nc}"] = by_speed(evaluate(lambda e: make_baseline("Pred-CHO", e), SEEDS, [60], n_cells=nc))
    for bl in [(0.2, 0.7), (0.5, 0.9)]:
        k = f"{bl[0]}-{bl[1]}"
        res[f"load@{k}"] = by_speed(drl_rows(C2, SEEDS, [60], bg_load=bl))
        res[f"Pred-CHO load@{k}"] = by_speed(evaluate(lambda e: make_baseline("Pred-CHO", e), SEEDS, [60], bg_load=bl))
    for me in [3.0, 6.0, 9.0]:
        # the fixed predictive rule with the same corrupted anchored forecaster
        import agents
        def mk(e, me=me):
            p = make_baseline("Pred-CHO", e); p.fc = agents.RSRPForecaster(e, me, 0, True); return p
        try:
            res[f"Pred-CHO map@{me}"] = by_speed(evaluate(mk, SEEDS, [60]))
        except Exception as ex:
            print("Pred-CHO map error run skipped:", ex)
    for k, x in res.items():
        x = x[60]
        print(k, {m: round(x[m][0], 3) for m in ["hof_per_min", "pp_ratio", "interruption_ms_per_s", "thr_mbps"]}, flush=True)
    save("robust_c2", {k: v[60] for k, v in res.items()})

elif part == "robust_r":
    res = {}
    for nc in [25, 60]:
        res[f"cells@{nc}"] = by_speed(drl_rows("DQN-tuned_CHO", SEEDS, [60], n_cells=nc))
    res["load@0.5-0.9"] = by_speed(drl_rows("DQN-tuned_CHO", SEEDS, [60], bg_load=(0.5, 0.9)))
    res["pos@20.0"] = by_speed(drl_rows("DQN-tuned_CHO", SEEDS, [60], pos_noise=20.0))
    for k, x in res.items():
        x = x[60]
        print(k, {m: round(x[m][0], 3) for m in ["hof_per_min", "pp_ratio", "interruption_ms_per_s", "thr_mbps"]}, flush=True)
    save("robust_r", {k: v[60] for k, v in res.items()})

elif part == "sens":
    res = {}
    for rm in [0.0, 1.0, 3.0, 5.0]:
        for sp in [3, 60]:
            res[f"ret@{rm}|{sp}"] = by_speed(drl_rows(C2, SEEDS, [sp], ret_margin=rm))[sp]
            print("ret", rm, sp, {m: round(res[f"ret@{rm}|{sp}"][m][0], 3) for m in ["hof_per_min", "pp_ratio", "interruption_ms_per_s", "thr_mbps"]}, flush=True)
    for h in [0.25, 0.5, 1.0]:
        for sp in [60, 120]:
            res[f"H@{h}|{sp}"] = by_speed(drl_rows(C2, SEEDS, [sp], h=h))[sp]
            print("H", h, sp, {m: round(res[f"H@{h}|{sp}"][m][0], 3) for m in ["hof_per_min", "pp_ratio", "interruption_ms_per_s", "thr_mbps"]}, flush=True)
    save("sens_c2", res)

elif part == "timing":
    from udn_env import UDNEnv, Config
    out = {}
    for tag in [C2, "UAP-DRL"]:
        ag = load(tag, 0)
        env = UDNEnv(Config(), seed=5000, speed_kmh=60); env.reset(); ag.bind(env, 0)
        for _ in range(50):
            ag.act(); ag.record(env.step())
        t_dec, t_fc = [], []
        for _ in range(200):
            t0 = time.perf_counter(); s, _, _ = ag.state(); q = ag.q.forward(s); t_dec.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); ag.fc.forecast(ag.kf, ag.h); t_fc.append(time.perf_counter() - t0)
        out[tag] = dict(decision_ms=1e3 * float(np.median(t_dec)), forecast_ms=1e3 * float(np.median(t_fc)),
                        params=int(sum(w.size for w in ag.q.W) + sum(b.size for b in ag.q.b)) if hasattr(ag.q, "W") else None)
        print(tag, out[tag], flush=True)
    save("timing", out)
