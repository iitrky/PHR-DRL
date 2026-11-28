"""Training / evaluation driver. Usage: python run.py quick|train|eval"""
import sys, json, time, pickle
import numpy as np
from udn_env import UDNEnv, Config
from agents import A3Policy, UAPDRL, PredCHOPolicy, CfgDRL, CfgDRL2


def run_episode(env, pol, T, drl=False):
    env.reset()
    if drl:
        pol.bind(env, seed=int(env.rng.integers(1e9)))
    n = int(T / env.cfg.dt)
    for _ in range(n):
        pol.act()
        ev = env.step()
        if drl:
            pol.record(ev)
    return env.summary()


def make_baseline(name, env):
    if name == "A3":
        return A3Policy(env, hom=3.0, ttt=0.16)
    if name == "A3-MRO":
        return A3Policy(env, mro=True)
    if name == "CHO":
        return A3Policy(env, hom=3.0, ttt=0.08, cho=True, cho_prep_off=1.0)
    if name.startswith("Pred-CHO"):
        hom, ttt = PRED_CHO_PARAMS
        return PredCHOPolicy(env, hom=hom, ttt=ttt, guard=0.0)
    raise KeyError(name)


PRED_CHO_PARAMS = (2.0, 0.04)   # tuned on training deployments (tune_predcho.py), guard = 0 dB


DRL_VARIANTS = {
    "UAP-DRL":        dict(use_pred=True, use_unc=True, use_res=True, lagrange=True),
    "Reactive-DDQN":  dict(use_pred=False, use_unc=False, use_res=False, lagrange=False),
    "w/o prediction": dict(use_pred=False, use_unc=False, use_res=True, lagrange=True),
    "w/o reservation": dict(use_pred=True, use_unc=True, use_res=False, lagrange=True),
    "w/o uncertainty": dict(use_pred=True, use_unc=False, use_res=True, lagrange=True),
    "w/o Lagrangian": dict(use_pred=True, use_unc=True, use_res=True, lagrange=False),
    "PHR-DRL (learned forecaster)": dict(use_pred=True, use_unc=False, use_res=True, lagrange=True, forecaster="learned"),
    "PHR-DRL (low interruption)": dict(use_pred=True, use_unc=True, use_res=True, lagrange=True, w_over=dict(intr=2.0, res=0.08)),
    "PHR-DRL-C": dict(use_pred=True, use_unc=False, use_res=True, lagrange=True, cls="cfg"),
    "PHR-DRL-C2": dict(use_pred=True, use_unc=False, use_res=True, lagrange=True, cls="cfg2"),
    "DQN-tuned CHO": dict(use_pred=False, use_unc=False, use_res=True, lagrange=True, cls="cfg2", reactive=True),
    "C2 w/o PP control": dict(use_pred=True, use_unc=False, use_res=True, lagrange=True, cls="cfg2", ret_margin=0.0, pp_lagrange=False),
    "C2 w/o return margin": dict(use_pred=True, use_unc=False, use_res=True, lagrange=True, cls="cfg2", ret_margin=0.0),
    "C2 w/o PP multiplier": dict(use_pred=True, use_unc=False, use_res=True, lagrange=True, cls="cfg2", pp_lagrange=False),
    "C2 w/o reservation": dict(use_pred=True, use_unc=False, use_res=False, lagrange=True, cls="cfg2"),
    "w/o anchoring": dict(use_pred=True, use_unc=True, use_res=True, lagrange=True, anchor=False),
}


def train(name, episodes=60, T=20.0, seed=0, log=None):
    kw = DRL_VARIANTS[name]
    env0 = UDNEnv(Config(), seed=1000)
    kw = dict(kw); c = kw.pop("cls", None); cls = {"cfg": CfgDRL, "cfg2": CfgDRL2}.get(c, UAPDRL)
    ag = cls(env0, seed=seed, name=name, **kw)
    hist = []
    for ep in range(episodes):
        env = UDNEnv(Config(), seed=1000 + ep)   # new deployment every episode
        ag.eps = max(0.02, 1.0 - ep / (0.5 * episodes))
        s = run_episode(env, ag, T, drl=True)
        s["ep"] = ep
        if ep % 5 == 4 and ep >= episodes // 3:
            # dual update from a greedy evaluation episode (exploration noise excluded)
            ag.train_mode = False
            g = run_episode(UDNEnv(Config(), seed=9000 + ep), ag, T, drl=True)
            ag.train_mode = True
            ag.end_episode(g)
            s["greedy_hof"] = g["hof_per_min"]; s["greedy_thr"] = g["thr_mbps"]
        s["lam"] = ag.lam
        hist.append(s)
        if log:
            print(f"[{name}] ep {ep:3d} eps {ag.eps:.2f} lam {ag.lam:5.2f} thr {s['thr_mbps']:.2f} "
                  f"HOF/min {s['hof_per_min']:.3f} PP {s['pp_ratio']:.3f} HO/s {s['ho_rate']:.3f}", flush=True)
    ag.train_mode = False
    ag.buf = None
    return ag, hist


def evaluate(pol_factory, seeds, speeds, T=30.0, drl=False, **envkw):
    out = []
    for sp in speeds:
        for sd in seeds:
            env = UDNEnv(Config(), seed=5000 + sd, speed_kmh=sp, **envkw)
            pol = pol_factory(env)
            s = run_episode(env, pol, T, drl=drl)
            s["speed"] = sp; s["seed"] = sd
            out.append(s)
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "quick":
        for b in ["A3", "A3-MRO", "CHO"]:
            t0 = time.time()
            r = evaluate(lambda e: make_baseline(b, e), [0], [3, 30, 60, 120], T=10)
            for x in r:
                print(b, x["speed"], {k: round(v, 3) for k, v in x.items() if isinstance(v, float)})
            print("time", time.time() - t0)
