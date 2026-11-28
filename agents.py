"""
Agents: 3GPP A3 baselines, conditional handover (CHO), and the proposed
uncertainty-aware proactive DRL (UAP-DRL) with its ablations.
Pure NumPy implementation (no deep-learning framework required).
"""
import numpy as np

KMH = 1.0 / 3.6


# ============================================================ mobility predictor
class KalmanPredictor:
    """Constant-velocity Kalman filter on noisy UE positions (vectorised over UEs)."""

    def __init__(self, n, dt, pos_std, q=2.0):
        self.n, self.dt, self.r, self.q = n, dt, pos_std ** 2, q
        self.x = None

    def _F(self, h):
        F = np.eye(4); F[0, 2] = F[1, 3] = h
        return F

    def _Q(self, h):
        q = self.q
        G = np.array([[h ** 2 / 2, 0], [0, h ** 2 / 2], [h, 0], [0, h]])
        return q * G @ G.T

    def init(self, z):
        self.x = np.concatenate([z, np.zeros_like(z)], 1)
        P = np.diag([self.r, self.r, 100.0, 100.0])
        self.P = np.repeat(P[None], self.n, 0)

    def update(self, z):
        if self.x is None:
            self.init(z); return
        F, Q = self._F(self.dt), self._Q(self.dt)
        self.x = self.x @ F.T
        self.P = F @ self.P @ F.T + Q
        H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1
        S = H @ self.P @ H.T + self.r * np.eye(2)
        K = self.P @ H.T @ np.linalg.inv(S)
        y = z - self.x[:, :2]
        self.x = self.x + np.einsum("nij,nj->ni", K, y)
        self.P = (np.eye(4) - K @ H) @ self.P

    def predict(self, h):
        F, Q = self._F(h), self._Q(h)
        x = self.x @ F.T
        P = F @ self.P @ F.T + Q
        return x[:, :2], np.sqrt(np.maximum(P[:, 0, 0], 1e-6)), np.sqrt(np.maximum(P[:, 1, 1], 1e-6))

    def speed(self):
        return np.linalg.norm(self.x[:, 2:], axis=1)


class RSRPForecaster:
    """Measurement-anchored differential RSRP forecast with sigma-point uncertainty.

    rsrp_hat(t+h) = L3(t) + [M(p_hat(t+h)) - M(p_hat(t))], M = (imperfect) radio map.
    Uncertainty = std of M over 5 sigma points of the predicted position.
    """

    def __init__(self, env, map_err_db=0.0, seed=0, anchor=True):
        self.env = env
        self.anchor = anchor
        rng = np.random.default_rng(seed + 991)
        self.err = None
        if map_err_db > 0:
            from scipy.ndimage import gaussian_filter
            e = rng.standard_normal(env.shadow.shape)
            for i in range(e.shape[0]):
                e[i] = gaussian_filter(e[i], 2.0, mode="wrap")
                e[i] = e[i] / e[i].std() * map_err_db
            self.err = e

    def _map(self, pos):
        env = self.env
        m = env.rsrp_at(pos)
        if self.err is not None:
            c = env.cfg
            g = np.clip(pos / c.grid_res, 0, env.gn - 1.001)
            i0 = np.rint(g[:, 0]).astype(int); j0 = np.rint(g[:, 1]).astype(int)
            m = m - self.err[:, i0, j0].T
        return m

    def forecast(self, kf, h):
        U = kf.n
        p_now = kf.x[:, :2]
        p_h, sx, sy = kf.predict(h)
        pts = [p_h, p_h + np.stack([sx, 0 * sx], 1), p_h - np.stack([sx, 0 * sx], 1),
               p_h + np.stack([0 * sy, sy], 1), p_h - np.stack([0 * sy, sy], 1)]
        a = self.env.cfg.area
        M = np.stack([self._map(np.clip(p, 0, a)) for p in pts])  # (5,U,C)
        w = np.array([0.4, 0.15, 0.15, 0.15, 0.15])[:, None, None]
        mu = (w * M).sum(0)
        sd = np.sqrt((w * (M - mu) ** 2).sum(0))
        if not self.anchor:          # ablation: trust the radio map's absolute level
            return mu, sd
        delta = mu - self._map(np.clip(p_now, 0, a))
        return self.env.l3 + delta, sd


# ============================================================ rule-based baselines
class A3Policy:
    """3GPP event-A3 HO with hysteresis (HOM) and time-to-trigger (TTT).
    mro=True: speed-dependent scaling of TTT/HOM (mobility-state scaling)."""

    name = "A3"

    def __init__(self, env, hom=3.0, ttt=0.16, mro=False, cho=False, cho_prep_off=1.0):
        self.env, self.hom, self.ttt, self.mro, self.cho = env, hom, ttt, mro, cho
        self.cho_prep_off = cho_prep_off
        U = env.cfg.n_ue
        self.timer = np.zeros(U)
        self.cand = np.full(U, -1)
        self.ptimer = np.zeros(U); self.pcand = np.full(U, -1)

    def _params(self):
        if not self.mro:
            return np.full(self.env.cfg.n_ue, self.hom), np.full(self.env.cfg.n_ue, self.ttt)
        v = self.env.vmean / KMH
        ttt = np.select([v < 10, v < 45, v < 90], [0.32, 0.16, 0.08], 0.04)
        hom = np.select([v < 10, v < 45], [4.0, 3.0], 2.0)
        return hom, ttt

    def act(self):
        env = self.env
        U = env.cfg.n_ue
        hom, ttt = self._params()
        l3 = env.l3
        s = l3[np.arange(U), env.serv]
        nb = l3.copy(); nb[np.arange(U), env.serv] = -np.inf
        best = nb.argmax(1); bv = nb.max(1)
        if self.cho:  # conditional HO: early preparation (reservation) at the A3-offset candidate
            pc = bv > s + self.cho_prep_off
            same = pc & (best == self.pcand)
            self.ptimer = np.where(same, self.ptimer + env.cfg.dt, 0.0)
            self.pcand = np.where(pc, best, -1)
            prep = self.ptimer >= 0.04
            u = np.where(prep & (env.res_cell != best))[0]
            env.reserve(u, best[u])
        cond = bv > s + hom
        same = cond & (best == self.cand)
        self.timer = np.where(same, self.timer + env.cfg.dt, np.where(cond, env.cfg.dt, 0.0))
        self.cand = np.where(cond, best, -1)
        fire = self.timer >= ttt
        u = np.where(fire)[0]
        env.request_ho(u, best[u])
        self.timer[fire] = 0.0


class PredCHOPolicy:
    """Non-learning proactive baseline: conditional HO driven by the same 0.5 s
    measurement-anchored forecast. Prepare (reserve) when forecast(nb) > forecast(serv) + 1 dB
    for 40 ms; execute when forecast(nb) > forecast(serv) + HOM for TTT."""
    name = "Pred-CHO"

    def __init__(self, env, hom=3.0, ttt=0.08, horizon=0.5, prep_off=1.0, guard=None):
        self.env, self.hom, self.ttt, self.h, self.prep_off = env, hom, ttt, horizon, prep_off
        self.guard = guard   # if set: also require current L3(target) > current L3(serving) + guard
        U = env.cfg.n_ue
        self.kf = KalmanPredictor(U, env.cfg.dt, env.cfg.pos_noise)
        self.fc = RSRPForecaster(env)
        self.timer = np.zeros(U); self.cand = np.full(U, -1)
        self.ptimer = np.zeros(U); self.pcand = np.full(U, -1)

    def act(self):
        env = self.env
        U = env.cfg.n_ue; idx = np.arange(U); dt = env.cfg.dt
        self.kf.update(env.pos + env.rng.normal(0, env.cfg.pos_noise, env.pos.shape))
        f, _ = self.fc.forecast(self.kf, self.h)
        s = f[idx, env.serv]
        nb = f.copy(); nb[idx, env.serv] = -np.inf
        best = nb.argmax(1); bv = nb.max(1)
        pc = bv > s + self.prep_off
        self.ptimer = np.where(pc & (best == self.pcand), self.ptimer + dt, np.where(pc, dt, 0.0))
        self.pcand = np.where(pc, best, -1)
        u = np.where((self.ptimer >= 0.04) & (env.res_cell != best))[0]
        env.reserve(u, best[u])
        cond = bv > s + self.hom
        if self.guard is not None:
            cond &= env.l3[idx, best] > env.l3[idx, env.serv] + self.guard
        self.timer = np.where(cond & (best == self.cand), self.timer + dt, np.where(cond, dt, 0.0))
        self.cand = np.where(cond, best, -1)
        fire = self.timer >= self.ttt
        u = np.where(fire)[0]
        env.request_ho(u, best[u])
        self.timer[fire] = 0.0


# ============================================================ NumPy DDQN
class MLP:
    def __init__(self, sizes, rng):
        self.W = [rng.standard_normal((a, b)) * np.sqrt(2.0 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.m = [np.zeros_like(w) for w in self.W + self.b]
        self.v = [np.zeros_like(w) for w in self.W + self.b]
        self.t = 0

    def forward(self, x, cache=False):
        hs = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.maximum(x, 0)
            hs.append(x)
        return (x, hs) if cache else x

    def backward(self, hs, gout, lr):
        gW, gb = [], []
        g = gout
        for i in reversed(range(len(self.W))):
            gW.insert(0, hs[i].T @ g); gb.insert(0, g.sum(0))
            if i > 0:
                g = (g @ self.W[i].T) * (hs[i] > 0)
        params = self.W + self.b
        grads = gW + gb
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k, (p, gr) in enumerate(zip(params, grads)):
            gr = np.clip(gr, -5, 5)
            self.m[k] = b1 * self.m[k] + (1 - b1) * gr
            self.v[k] = b2 * self.v[k] + (1 - b2) * gr ** 2
            mh = self.m[k] / (1 - b1 ** self.t); vh = self.v[k] / (1 - b2 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + eps)

    def copy_from(self, other, tau=1.0):
        for a, b in zip(self.W + self.b, other.W + other.b):
            a *= (1 - tau); a += tau * b


class Replay:
    def __init__(self, cap, sdim, rng, adim=7):
        self.s = np.zeros((cap, sdim), np.float32); self.s2 = np.zeros_like(self.s)
        self.a = np.zeros(cap, int); self.r = np.zeros(cap, np.float32)
        self.m2 = np.zeros((cap, adim), bool)
        self.cap, self.i, self.n, self.rng = cap, 0, 0, rng

    def add(self, s, a, r, s2, m2):
        k = len(a)
        idx = (self.i + np.arange(k)) % self.cap
        self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.m2[idx] = s, a, r, s2, m2
        self.i = (self.i + k) % self.cap; self.n = min(self.n + k, self.cap)

    def sample(self, b):
        j = self.rng.integers(0, self.n, b)
        return self.s[j], self.a[j], self.r[j], self.s2[j], self.m2[j]


class UAPDRL:
    """Uncertainty-Aware Proactive DRL (proposed) and ablations via flags.

    State (per UE, K=3 neighbours + serving): for each cell [L3, forecast, forecast std,
    utilisation, own-reservation flag] + [speed, time since HO, serving SINR, prep flag].
    Actions: 0 stay | 1..3 HO to neighbour j | 4..6 reserve PRBs at neighbour j.
    Reward: throughput - lambda*HOF - w_pp*PP - w_int*interruption - w_ho*HO - reservation cost,
    with a Lagrangian multiplier lambda adapted to meet a HOF budget (constrained MDP).
    """
    K = 3
    A = 7
    SDIM = 4 * 5 + 4

    def __init__(self, env, use_pred=True, use_unc=True, use_res=True, lagrange=True,
                 horizon=0.5, seed=0, hof_target=0.2, lam0=4.0, name="UAP-DRL",
                 map_err_db=0.0, decision_every=5, anchor=True, forecaster="anchored", w_over=None):
        self.env, self.use_pred, self.use_unc, self.use_res = env, use_pred, use_unc, use_res
        self.lagrange, self.h, self.name = lagrange, horizon, name
        self.rng = np.random.default_rng(seed)
        self.q = MLP([self.SDIM, 128, 128, self.A], self.rng)
        self.qt = MLP([self.SDIM, 128, 128, self.A], self.rng); self.qt.copy_from(self.q)
        self.buf = Replay(200000, self.SDIM, self.rng, self.A)
        self.lam, self.hof_target = lam0, hof_target
        self.eps, self.gamma, self.lr = 1.0, 0.9, 5e-4
        self.w = dict(pp=3.0, intr=0.5, ho=0.08, res=0.15)
        if w_over:
            self.w.update(w_over)
        self.map_err_db = map_err_db
        self.anchor = anchor
        self.forecaster = forecaster
        self.every = decision_every
        self.train_mode = True

    # ---------------------------------------------------------------- episode hooks
    def bind(self, env, seed=0):
        self.env = env
        c = env.cfg
        self.kf = KalmanPredictor(c.n_ue, c.dt, c.pos_noise)
        self.fc = RSRPForecaster(env, self.map_err_db, seed, getattr(self, 'anchor', True))
        self.k = 0
        self.hist = None
        if getattr(self, "forecaster", "anchored") == "learned" and not hasattr(self, "lf"):
            import pickle
            self.lf = pickle.load(open("models/learned_forecaster.pkl", "rb"))
        self.prev = None
        self.acc = np.zeros(c.n_ue)
        self.acc_n = 0
        self.ev_hof = np.zeros(c.n_ue); self.ev_pp = np.zeros(c.n_ue)
        self.ev_int = np.zeros(c.n_ue); self.ev_ho = np.zeros(c.n_ue)
        self.observe_pos()

    def observe_pos(self):
        env = self.env
        z = env.pos + env.rng.normal(0, env.cfg.pos_noise, env.pos.shape)
        self.kf.update(z)

    def record(self, ev):
        self.acc += ev["thr"]; self.acc_n += 1
        self.ev_hof += ev["hof"]; self.ev_pp += ev["pp"]
        self.ev_int += ev["intr"]; self.ev_ho += ev["ho"]

    # ---------------------------------------------------------------- state
    def state(self):
        env = self.env
        U = env.cfg.n_ue
        idx = np.arange(U)
        if self.use_pred and getattr(self, "forecaster", "anchored") == "learned":
            from learned_forecaster import feats, HIST
            if self.hist is None:
                self.hist = [env.l3.copy() for _ in range(HIST + 1)]
            self.hist = self.hist[1:] + [env.l3.copy()]
            h = np.array(self.hist).reshape(HIST + 1, -1)
            pred = env.l3 + self.lf.forward(feats(h))[:, 0].reshape(env.l3.shape)
            sd = np.zeros_like(env.l3)
        elif self.use_pred:
            pred, sd = self.fc.forecast(self.kf, self.h)
        else:
            pred, sd = env.l3, np.zeros_like(env.l3)
        nb = env.neighbours(self.K, pred if self.use_pred else None)
        cells = np.concatenate([env.serv[:, None], nb], 1)  # (U,4)
        l3 = env.l3[idx[:, None], cells]
        pr = pred[idx[:, None], cells] if self.use_pred else np.zeros_like(l3)
        sdv = sd[idx[:, None], cells] if (self.use_pred and self.use_unc) else np.zeros_like(l3)
        ut = env.util[cells]
        own = ((env.res_cell[:, None] == cells) & (env.res_until[:, None] > env.t)).astype(float)
        sref = l3[:, :1]
        pref = pr[:, :1]
        f = np.stack([np.concatenate([(sref + 90) / 20, (l3[:, 1:] - sref) / 10], 1),
                      (pr - pref) / 10 * (1 if self.use_pred else 0) + (pref - sref) / 10 * (1 if self.use_pred else 0) * (np.arange(4) == 0),
                      sdv / 5, ut, own], 2)
        g = np.stack([self.kf.speed() / 30, np.clip(env.t - env.last_ho_t, 0, 3) / 3,
                      np.clip(env.sinr, -15, 30) / 15, (env.prep_target >= 0).astype(float)], 1)
        s = np.concatenate([f.reshape(U, -1), g], 1).astype(np.float32)
        mask = np.ones((U, self.A), bool)
        if not self.use_res:
            mask[:, 4:] = False
        busy = (env.prep_target >= 0) | (env.outage_until > env.t)
        mask[busy, 1:] = False
        return s, mask, cells

    def _greedy(self, s, mask):
        qv = self.q.forward(s)
        qv = np.where(mask, qv, -1e9)
        return qv.argmax(1)

    # ---------------------------------------------------------------- control
    def act(self):
        env = self.env
        self.observe_pos()
        self.k += 1
        if self.k % self.every:
            return
        s, mask, cells = self.state()
        U = env.cfg.n_ue
        if self.prev is not None and self.train_mode:
            ps, pa, pm, pcell = self.prev
            thr = self.acc / max(self.acc_n, 1)
            held = (env.res_cell >= 0) & (env.res_until > env.t)
            res_cost = held * (1 + env.util[np.clip(env.res_cell, 0, None)])
            r = (thr / 20.0 - self.lam * self.ev_hof - self.w["pp"] * self.ev_pp
                 - self.w["intr"] * self.ev_int * 10 - self.w["ho"] * self.ev_ho
                 - self.w["res"] * res_cost)
            self.buf.add(ps, pa, r.astype(np.float32), s, mask)
            for _ in range(2):
                self.learn()
        a = self._greedy(s, mask)
        if self.train_mode:
            explore = self.rng.random(U) < self.eps
            if explore.any():
                ra = np.array([0 if self.rng.random() < 0.5 else self.rng.choice(np.where(m)[0])
                               for m in mask[explore]])
                a[explore] = ra
        u = np.arange(U)
        ho = (a >= 1) & (a <= 3)
        rs = a >= 4
        env.request_ho(u[ho], cells[u[ho], a[ho]])
        env.reserve(u[rs], cells[u[rs], a[rs] - 3])
        self.shield()
        self.prev = (s, a, mask, cells)
        self.acc[:] = 0; self.acc_n = 0
        self.ev_hof[:] = 0; self.ev_pp[:] = 0; self.ev_int[:] = 0; self.ev_ho[:] = 0

    def shield(self):
        """Safety fallback shared by all DRL variants: if the serving SINR is below
        -5 dB and the best neighbour is >= 3 dB stronger (L3), hand over immediately."""
        env = self.env
        U = env.cfg.n_ue
        idx = np.arange(U)
        nb = env.l3.copy(); nb[idx, env.serv] = -np.inf
        best = nb.argmax(1)
        crit = (env.sinr < -5.0) & (nb.max(1) > env.l3[idx, env.serv] + 3.0) & (env.prep_target < 0)
        u = idx[crit]
        env.request_ho(u, best[u])

    def learn(self, b=256):
        if self.buf.n < 2000:
            return
        s, a, r, s2, m2 = self.buf.sample(b)
        q2o = np.where(m2, self.q.forward(s2), -1e9).argmax(1)
        q2t = self.qt.forward(s2)[np.arange(b), q2o]
        y = r + self.gamma * q2t
        qv, hs = self.q.forward(s, cache=True)
        td = qv[np.arange(b), a] - y
        g = np.zeros_like(qv)
        g[np.arange(b), a] = np.clip(td, -1, 1) / b   # Huber gradient
        self.q.backward(hs, g, self.lr)
        self.qt.copy_from(self.q, 0.01)

    def end_episode(self, summary):
        if self.lagrange:
            self.lam = float(np.clip(self.lam + 1.0 * (summary["hof_per_min"] - self.hof_target), 1.0, 20.0))


class CfgDRL(UAPDRL):
    """PHR-DRL-C: the DRL agent CONFIGURES a 3GPP-style predictive conditional handover per UE
    instead of issuing HO commands. Every 100 ms it picks (HOM, TTT) for each UE from a discrete
    set; between decisions the forecast-driven CHO rule (prepare at +1 dB for 40 ms, execute at
    +HOM for TTT with current-link guard) runs every 20 ms with those per-UE parameters.
    Standards-compliant: the RAN only ever executes CHO with UE-specific parameters."""
    HOMS = np.array([1.0, 2.0, 3.0, 5.0])
    TTTS = np.array([0.04, 0.16])
    A = 8

    def bind(self, env, seed=0):
        super().bind(env, seed)
        U = env.cfg.n_ue
        self.hom = np.full(U, 2.0); self.ttt = np.full(U, 0.04)
        self.timer = np.zeros(U); self.cand = np.full(U, -1)
        self.ptimer = np.zeros(U); self.pcand = np.full(U, -1)

    def _rule(self, f):
        env = self.env; U = env.cfg.n_ue; idx = np.arange(U); dt = env.cfg.dt
        s = f[idx, env.serv]
        nb = f.copy(); nb[idx, env.serv] = -np.inf
        best = nb.argmax(1); bv = nb.max(1)
        pc = bv > s + 1.0
        self.ptimer = np.where(pc & (best == self.pcand), self.ptimer + dt, np.where(pc, dt, 0.0))
        self.pcand = np.where(pc, best, -1)
        u = np.where((self.ptimer >= 0.04) & (env.res_cell != best))[0]
        if self.use_res:
            env.reserve(u, best[u])
        cond = (bv > s + self.hom) & (env.l3[idx, best] > env.l3[idx, env.serv])
        self.timer = np.where(cond & (best == self.cand), self.timer + dt, np.where(cond, dt, 0.0))
        self.cand = np.where(cond, best, -1)
        fire = self.timer >= self.ttt
        u = np.where(fire)[0]
        env.request_ho(u, best[u])
        self.timer[fire] = 0.0

    def act(self):
        env = self.env
        self.observe_pos()
        f, _ = self.fc.forecast(self.kf, self.h)
        self._rule(f)
        self.k += 1
        if self.k % self.every:
            return
        self._decide()

    def _decide(self):
        env = self.env
        s, _, cells = self.state()
        U = env.cfg.n_ue
        mask = np.ones((U, self.A), bool)
        if self.prev is not None and self.train_mode:
            ps, pa, pm, pcell = self.prev
            thr = self.acc / max(self.acc_n, 1)
            held = (env.res_cell >= 0) & (env.res_until > env.t)
            res_cost = held * (1 + env.util[np.clip(env.res_cell, 0, None)])
            r = (thr / 20.0 - self.lam * self.ev_hof - self.w["pp"] * self.ev_pp
                 - self.w["intr"] * self.ev_int * 10 - self.w["ho"] * self.ev_ho
                 - self.w["res"] * res_cost)
            self.buf.add(ps, pa, r.astype(np.float32), s, mask)
            for _ in range(2):
                self.learn()
        a = self._greedy(s, mask)
        if self.train_mode:
            explore = self.rng.random(U) < self.eps
            a[explore] = self.rng.integers(0, self.A, explore.sum())
        nt = len(self.TTTS); self.hom = self.HOMS[a // nt]; self.ttt = self.TTTS[a % nt]
        self.shield()
        self.prev = (s, a, mask, cells)
        self.acc[:] = 0; self.acc_n = 0
        self.ev_hof[:] = 0; self.ev_pp[:] = 0; self.ev_int[:] = 0; self.ev_ho[:] = 0


class CfgDRL2(CfgDRL):
    """PHR-DRL-C (final): learned per-UE CHO configuration with ping-pong control.
    Additions over CfgDRL:
      (i)  wider TTT set {40,160,320} ms -> 12 actions (HOM x TTT);
      (ii) return-HO hysteresis in the execution rule: a HO back to the previous serving cell
           within the ping-pong window needs an extra margin ret_margin dB;
      (iii) a second Lagrange multiplier lam_pp on ping-pong events with budget pp_target
           (two-constraint CMDP, dual ascent from greedy episodes).
    reactive=True gives the DQN-tuned *reactive* CHO baseline: the rule and the state use the
    current L3 measurements instead of forecasts (no prediction)."""
    TTTS = np.array([0.04, 0.16, 0.32])
    A = 12

    def __init__(self, env, ret_margin=3.0, pp_target=0.04, lam_pp0=3.0, pp_lagrange=True,
                 reactive=False, **kw):
        self.ret_margin, self.pp_target = ret_margin, pp_target
        self.pp_lagrange, self.reactive = pp_lagrange, reactive
        if reactive:
            kw["use_pred"] = False
        super().__init__(env, **kw)
        self.w["pp"] = lam_pp0

    def _rule(self, f):
        env = self.env; U = env.cfg.n_ue; idx = np.arange(U); dt = env.cfg.dt
        if self.ret_margin > 0:
            ret = (env.prev_serv >= 0) & ((env.t - env.last_ho_t) < env.cfg.t_pp)
            f = f.copy()
            f[idx[ret], env.prev_serv[ret]] -= self.ret_margin
        super()._rule(f)

    def act(self):
        if not self.reactive:
            return super().act()
        # reactive variant: identical control loop, but the CHO rule sees current L3 only
        env = self.env
        self.observe_pos()
        self._rule(env.l3)
        self.k += 1
        if self.k % self.every:
            return
        f_saved = self.fc.forecast
        try:
            self.fc.forecast = lambda kf, h: (env.l3, np.zeros_like(env.l3))
            CfgDRL._decide(self)
        finally:
            self.fc.forecast = f_saved

    def end_episode(self, summary):
        super().end_episode(summary)
        if self.pp_lagrange:
            self.w["pp"] = float(np.clip(self.w["pp"] + 20.0 * (summary["pp_ratio"] - self.pp_target), 0.5, 20.0))
