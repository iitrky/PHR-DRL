"""Measurement-only learned RSRP forecaster (MLP on L3 history), in the spirit of
RSRP time-series forecasting for proactive HO (e.g. Park et al., IEEE Network 2024).

Per (UE, cell): input = [L3(t) - L3(t - k*100 ms), k = 1..10] (dB) + [L3(t)+90]/20,
output = mean RSRP(t + H) - L3(t). Trained offline on training deployments with A3 behaviour.
Also reports forecast RMSE of persistence, Kalman+anchored map, Kalman+absolute map, learned MLP.
"""
import numpy as np, pickle, json, sys
from udn_env import UDNEnv, Config
from agents import A3Policy, MLP, KalmanPredictor, RSRPForecaster

HIST, STEP, HZ = 10, 5, 5   # 10 past epochs, epoch = 5 sim steps (100 ms), horizon 5 epochs = 0.5 s


def feats(l3_hist):
    """l3_hist: (HIST+1, N) oldest..newest -> (N, HIST+1)"""
    cur = l3_hist[-1]
    d = cur[None, :] - l3_hist[:-1]          # (HIST, N)
    return np.concatenate([d.T / 5.0, ((cur + 90) / 20)[:, None]], 1).astype(np.float32)


def collect(seeds, T=20.0, kmax=6):
    X, Y = [], []
    for sd in seeds:
        env = UDNEnv(Config(), seed=sd); env.reset()
        pol = A3Policy(env)
        n = int(T / env.cfg.dt)
        L3, MU = [], []
        for k in range(n):
            pol.act(); env.step()
            if k % STEP == 0:
                L3.append(env.l3.copy()); MU.append(env.mean_rsrp.copy())
        L3 = np.array(L3); MU = np.array(MU)          # (E,U,C)
        E, U, C = L3.shape
        for t in range(HIST, E - HZ):
            top = np.argsort(-L3[t], 1)[:, :kmax]     # relevant cells only
            uu = np.repeat(np.arange(U), kmax); cc = top.ravel()
            h = L3[t - HIST:t + 1][:, uu, cc]
            X.append(feats(h)); Y.append((MU[t + HZ][uu, cc] - L3[t][uu, cc]).astype(np.float32))
    return np.concatenate(X), np.concatenate(Y)


def train(X, Y, epochs=15, seed=0):
    rng = np.random.default_rng(seed)
    net = MLP([X.shape[1], 64, 64, 1], rng)
    n = len(X); b = 512
    for ep in range(epochs):
        idx = rng.permutation(n)
        for i in range(0, n, b):
            j = idx[i:i + b]
            out, hs = net.forward(X[j], cache=True)
            g = 2 * (out[:, 0] - Y[j])[:, None] / len(j)
            net.backward(hs, g, 1e-3)
    return net


def rmse_eval(net, seeds, speeds=(3, 30, 60, 120), T=20.0, map_errs=(0.0, 6.0)):
    """Forecast RMSE (dB) at H = 0.5 s on the top-4 cells per UE, on unseen deployments."""
    out = {}
    for sp in speeds:
        acc = {}
        for sd in seeds:
            env = UDNEnv(Config(), seed=sd, speed_kmh=sp); env.reset()
            pol = A3Policy(env)
            kf = KalmanPredictor(env.cfg.n_ue, env.cfg.dt, env.cfg.pos_noise)
            fcs = {me: (RSRPForecaster(env, me, sd, True), RSRPForecaster(env, me, sd, False)) for me in map_errs}
            n = int(T / env.cfg.dt)
            L3, MU, P = [], [], []
            for k in range(n):
                pol.act(); env.step()
                kf.update(env.pos + env.rng.normal(0, env.cfg.pos_noise, env.pos.shape))
                if k % STEP == 0:
                    L3.append(env.l3.copy()); MU.append(env.mean_rsrp.copy())
                    pr = {}
                    for me, (fa, fb) in fcs.items():
                        pr[f"anchored@{me}"] = fa.forecast(kf, 0.5)[0]
                        pr[f"absolute@{me}"] = fb.forecast(kf, 0.5)[0]
                    P.append(pr)
            L3 = np.array(L3); MU = np.array(MU); E, U, C = L3.shape
            for t in range(HIST, E - HZ):
                top = np.argsort(-L3[t], 1)[:, :4]
                uu = np.repeat(np.arange(U), 4); cc = top.ravel()
                truth = MU[t + HZ][uu, cc]
                cands = {"persistence": L3[t][uu, cc],
                         "learned MLP": L3[t][uu, cc] + net.forward(feats(L3[t - HIST:t + 1][:, uu, cc]))[:, 0]}
                for kname, v in P[t].items():
                    cands[kname] = v[uu, cc]
                for kname, v in cands.items():
                    acc.setdefault(kname, []).append((v - truth) ** 2)
        out[sp] = {k: float(np.sqrt(np.concatenate(v).mean())) for k, v in acc.items()}
        print(sp, {k: round(v, 2) for k, v in out[sp].items()}, flush=True)
    return out


if __name__ == "__main__":
    X, Y = collect(range(1000, 1040))
    print("samples", X.shape, flush=True)
    net = train(X, Y)
    pickle.dump(net, open("models/learned_forecaster.pkl", "wb"))
    r = rmse_eval(net, range(5000, 5004))
    json.dump(r, open("results/forecast_rmse.json", "w"), indent=1)
