"""
Ultra-dense 5G small-cell network simulator for proactive handover (HO) and
resource reservation research.

System-level, discrete-time (dt = 20 ms) simulator implementing:
  * hard-core Poisson small-cell deployment (3GPP UMi-Street-Canyon NLOS path loss)
  * spatially-correlated log-normal shadowing per cell (Gudmundson model, d_corr = 10 m)
  * Gauss-Markov UE mobility with per-UE speed classes
  * L3-filtered RSRP measurements (3GPP TS 38.331 filter, k = 4)
  * load-coupled SINR, PRB-share throughput
  * RLF model (Qout/Qin, T310), HO preparation/execution, admission control,
    contention-based vs contention-free (reserved) RACH, ping-pong detection
  * proactive PRB reservation at candidate targets (the resource-allocation action)
"""
import numpy as np
from scipy.ndimage import gaussian_filter

KMH = 1.0 / 3.6


class Config:
    area = 500.0            # m (square)
    n_cells = 40            # small cells -> 160 cells/km^2
    min_isd = 35.0          # hard-core distance (m)
    n_ue = 50
    dt = 0.02               # s
    fc_ghz = 3.5
    ptx_dbm = 30.0
    h_bs, h_ue = 10.0, 1.5
    sigma_sf = 6.0          # dB
    d_corr = 10.0           # m
    grid_res = 5.0          # m
    bw_hz = 20e6
    n_prb = 106
    nf_db = 9.0
    l3_k = 4
    meas_noise_db = 1.5     # L1 measurement noise std
    q_out, q_in = -8.0, -6.0
    t310 = 0.2              # s
    t_reest = 0.3           # s re-establishment outage after RLF / HOF
    t_prep = 0.04           # s HO preparation (X2/Xn signalling)
    t_int_cf = 0.012        # s interruption with contention-free RACH (reserved)
    t_int_cb = 0.030        # s base interruption with contention-based RACH
    t_rach_retx = 0.020     # s per RACH retransmission
    t_pp = 1.0              # s ping-pong window
    t_early = 1.0           # s window for too-early HOF after HO
    admit_thr = 0.95        # target utilisation above which non-reserved HO is rejected
    ue_prb = 8              # PRB demand of a tagged UE
    res_prb = 8             # PRBs reserved per proactive reservation
    t_res = 1.0             # s reservation lifetime
    gm_alpha = 0.85         # Gauss-Markov memory per second
    pos_noise = 3.0         # m (GNSS / positioning error std)


def pathloss_umi_nlos(d2d, cfg):
    d3d = np.sqrt(d2d ** 2 + (cfg.h_bs - cfg.h_ue) ** 2)
    d3d = np.maximum(d3d, 10.0)
    pl_los = 32.4 + 21.0 * np.log10(d3d) + 20.0 * np.log10(cfg.fc_ghz)
    pl_nlos = 22.4 + 35.3 * np.log10(d3d) + 21.3 * np.log10(cfg.fc_ghz) - 0.3 * (cfg.h_ue - 1.5)
    return np.maximum(pl_los, pl_nlos)


class UDNEnv:
    def __init__(self, cfg=None, seed=0, speed_kmh=None, n_cells=None, bg_load=None,
                 pos_noise=None):
        self.cfg = cfg or Config()
        c = self.cfg
        if n_cells is not None:
            c.n_cells = n_cells
        if pos_noise is not None:
            c.pos_noise = pos_noise
        self.rng = np.random.default_rng(seed)
        self.speed_kmh = speed_kmh
        self.bg_load_range = bg_load if bg_load is not None else (0.2, 0.7)
        self._deploy()
        self._shadow_maps()
        self.noise_dbm = -174 + 10 * np.log10(c.bw_hz) + c.nf_db
        self.alpha_l3 = 1.0 / (2 ** (c.l3_k / 4.0))

    # ------------------------------------------------------------------ setup
    def _deploy(self):
        c, r = self.cfg, self.rng
        pts = []
        tries = 0
        while len(pts) < c.n_cells and tries < 100000:
            p = r.uniform(0, c.area, 2)
            if all(np.hypot(*(p - q)) >= c.min_isd for q in pts):
                pts.append(p)
            tries += 1
        self.bs = np.array(pts)
        self.C = len(self.bs)

    def _shadow_maps(self):
        c, r = self.cfg, self.rng
        n = int(c.area / c.grid_res) + 1
        sig = c.d_corr / c.grid_res
        maps = r.standard_normal((self.C, n, n))
        for i in range(self.C):
            maps[i] = gaussian_filter(maps[i], sigma=sig, mode="wrap")
            maps[i] = maps[i] / maps[i].std() * c.sigma_sf
        self.shadow = maps
        self.gn = n

    def rsrp_at(self, pos):
        """Mean RSRP (dBm) of every cell at positions pos (N,2) -> (N,C). Radio-map lookup."""
        c = self.cfg
        d = np.linalg.norm(pos[:, None, :] - self.bs[None, :, :], axis=2)
        pl = pathloss_umi_nlos(d, c)
        g = np.clip(pos / c.grid_res, 0, self.gn - 1.001)
        i0 = g[:, 0].astype(int); j0 = g[:, 1].astype(int)
        fx = g[:, 0] - i0; fy = g[:, 1] - j0
        S = self.shadow
        sh = (S[:, i0, j0] * (1 - fx) * (1 - fy) + S[:, i0 + 1, j0] * fx * (1 - fy)
              + S[:, i0, j0 + 1] * (1 - fx) * fy + S[:, i0 + 1, j0 + 1] * fx * fy).T
        # total PRB-level RSRP -> per-RE RSRP is offset; we use wideband received power
        return c.ptx_dbm - pl - sh

    # ------------------------------------------------------------------ episode
    def reset(self):
        c, r = self.cfg, self.rng
        U = c.n_ue
        self.t = 0.0
        self.pos = r.uniform(0, c.area, (U, 2))
        if self.speed_kmh is None:
            self.vmean = r.choice([3, 30, 60, 120], U) * KMH
        else:
            self.vmean = np.full(U, self.speed_kmh * KMH)
        ang = r.uniform(0, 2 * np.pi, U)
        self.heading_mean = ang.copy()
        self.vel = np.stack([np.cos(ang), np.sin(ang)], 1) * self.vmean[:, None]
        self.bg = r.uniform(*self.bg_load_range, self.C)
        mean = self.rsrp_at(self.pos)
        self.l3 = mean + r.normal(0, c.meas_noise_db, mean.shape)
        self.serv = np.argmax(self.l3, 1)
        self.prev_serv = np.full(U, -1)
        self.last_ho_t = np.full(U, -10.0)
        self.below_t = np.zeros(U)
        self.outage_until = np.zeros(U)       # interruption / re-establishment
        self.prep_target = np.full(U, -1)
        self.prep_done_t = np.zeros(U)
        self.prep_reserved = np.zeros(U, bool)
        self.res_cell = np.full(U, -1)        # reservation held by each UE
        self.res_until = np.zeros(U)
        self.sinr = np.zeros(U)
        self.thr = np.zeros(U)
        self.mean_rsrp = mean
        self._update_radio()
        self.stats = dict(ho=0, hof=0, rlf=0, pp=0, adm_rej=0, int_time=0.0,
                          ho_lat=[], thr_sum=0.0, thr_n=0, outage_steps=0, res_prb_time=0.0,
                          ue_time=0.0)
        return self

    def _loads(self):
        c = self.cfg
        n_c = np.bincount(self.serv, minlength=self.C)
        res = np.zeros(self.C)
        act = self.res_cell >= 0
        np.add.at(res, self.res_cell[act], c.res_prb)
        util = np.clip(self.bg + (n_c * c.ue_prb + res) / c.n_prb, 0, 1)      # admission view
        self.tx_util = np.clip(self.bg + n_c * c.ue_prb / c.n_prb, 0.05, 1)   # radiating PRBs
        return util, n_c, res

    def _update_radio(self):
        c = self.cfg
        util, n_c, res = self._loads()
        self.util, self.n_c, self.res = util, n_c, res
        p = 10 ** (self.mean_rsrp / 10)  # mW
        U = c.n_ue
        idx = np.arange(U)
        ps = p[idx, self.serv]
        interf = (p * self.tx_util[None, :]).sum(1) - ps * self.tx_util[self.serv]
        sinr = ps / (interf + 10 ** (self.noise_dbm / 10))
        self.sinr = 10 * np.log10(sinr)
        avail = np.maximum(c.n_prb * (1 - self.bg) - res, 1.0)
        share = np.minimum(avail[self.serv] / np.maximum(n_c[self.serv], 1), 4 * c.ue_prb)
        se = np.minimum(np.log2(1 + sinr), 7.4) * 0.75
        self.thr = share * 12 * 15e3 * 14 / 1e-3 / 14 * se / 1e6  # Mbps ~ PRB*180kHz*SE
        self.thr = share * 0.18 * se  # Mbps (180 kHz per PRB)

    def neighbours(self, k, use_pred=None):
        """Top-k non-serving candidate cells (by predicted RSRP if given else L3)."""
        score = (use_pred if use_pred is not None else self.l3).copy()
        score[np.arange(len(score)), self.serv] = -np.inf
        return np.argsort(-score, 1)[:, :k]

    # ------------------------------------------------------------------ actions
    def request_ho(self, ue, target):
        """Start HO preparation of UE to target (vectorised over masks of UEs)."""
        c = self.cfg
        for u, tg in zip(ue, target):
            if self.prep_target[u] >= 0 or self.outage_until[u] > self.t or tg == self.serv[u]:
                continue
            reserved = (self.res_cell[u] == tg) and (self.res_until[u] > self.t)
            if not reserved and self.util[tg] >= c.admit_thr:
                self.stats["adm_rej"] += 1
                continue
            self.prep_target[u] = tg
            self.prep_done_t[u] = self.t + c.t_prep
            self.prep_reserved[u] = reserved

    def reserve(self, ue, cell):
        c = self.cfg
        for u, cl in zip(ue, cell):
            if cl == self.serv[u]:
                continue
            self.res_cell[u] = cl
            self.res_until[u] = self.t + c.t_res

    # ------------------------------------------------------------------ dynamics
    def _move(self):
        c, r = self.cfg, self.rng
        a = c.gm_alpha ** c.dt
        U = c.n_ue
        # Gauss-Markov velocity
        mean_v = np.stack([np.cos(self.heading_mean), np.sin(self.heading_mean)], 1) * self.vmean[:, None]
        sig = self.vmean[:, None] * 0.35
        self.vel = a * self.vel + (1 - a) * mean_v + np.sqrt(1 - a ** 2) * sig * r.standard_normal((U, 2))
        self.heading_mean += r.normal(0, 0.15, U) * np.sqrt(c.dt)
        self.pos = self.pos + self.vel * c.dt
        # reflect on borders
        for d in range(2):
            lo = self.pos[:, d] < 0
            hi = self.pos[:, d] > c.area
            self.pos[lo, d] = -self.pos[lo, d]
            self.pos[hi, d] = 2 * c.area - self.pos[hi, d]
            flip = lo | hi
            self.vel[flip, d] *= -1
            if flip.any():
                vm = np.stack([np.cos(self.heading_mean[flip]), np.sin(self.heading_mean[flip])], 1)
                vm[:, d] *= -1
                self.heading_mean[flip] = np.arctan2(vm[:, 1], vm[:, 0])

    def step(self):
        """Advance one dt. Returns per-UE event dict for reward attribution."""
        c, r = self.cfg, self.rng
        U = c.n_ue
        self._move()
        self.t += c.dt
        self.mean_rsrp = self.rsrp_at(self.pos)
        meas = self.mean_rsrp + r.normal(0, c.meas_noise_db, self.mean_rsrp.shape)
        self.l3 = (1 - self.alpha_l3) * self.l3 + self.alpha_l3 * meas
        self.res_cell[self.res_until <= self.t] = -1

        ev_ho = np.zeros(U, bool); ev_hof = np.zeros(U, bool); ev_pp = np.zeros(U, bool)
        ev_rlf = np.zeros(U, bool); ev_int = np.zeros(U)

        # ---- HO execution
        done = (self.prep_target >= 0) & (self.prep_done_t <= self.t)
        for u in np.where(done)[0]:
            tg = self.prep_target[u]
            self.prep_target[u] = -1
            if self.outage_until[u] > self.t:
                continue
            # target SINR check (too-early / wrong cell)
            p = 10 ** (self.mean_rsrp[u] / 10)
            interf = (p * self.tx_util).sum() - p[tg] * self.tx_util[tg]
            s_t = 10 * np.log10(p[tg] / (interf + 10 ** (self.noise_dbm / 10)))
            old = self.serv[u]
            self.stats["ho"] += 1
            ev_ho[u] = True
            if self.prep_reserved[u]:
                t_int = c.t_int_cf
                self.res_cell[u] = -1
            else:
                pcoll = min(0.1 + 0.5 * self.util[tg], 0.9)
                n_retx = r.geometric(1 - pcoll) - 1
                t_int = c.t_int_cb + n_retx * c.t_rach_retx
            if s_t < c.q_out:
                # HO failure during execution -> re-establishment
                self.stats["hof"] += 1
                ev_hof[u] = True
                best = np.argmax(self.l3[u])
                self.prev_serv[u] = old
                self.serv[u] = best
                self.outage_until[u] = self.t + c.t_reest
                ev_int[u] = c.t_reest
                self.stats["ho_lat"].append(c.t_prep + c.t_reest)
            else:
                if tg == self.prev_serv[u] and (self.t - self.last_ho_t[u]) < c.t_pp:
                    self.stats["pp"] += 1
                    ev_pp[u] = True
                self.prev_serv[u] = old
                self.serv[u] = tg
                self.outage_until[u] = self.t + t_int
                ev_int[u] = t_int
                self.stats["ho_lat"].append(c.t_prep + t_int)
            self.last_ho_t[u] = self.t
            self.below_t[u] = 0.0
        self._update_radio()

        # ---- RLF (T310)
        in_out = self.outage_until > self.t
        bad = (self.sinr < c.q_out) & ~in_out
        self.below_t = np.where(bad, self.below_t + c.dt, np.where(self.sinr > c.q_in, 0.0, self.below_t))
        rlf = self.below_t >= c.t310
        for u in np.where(rlf)[0]:
            self.stats["rlf"] += 1
            ev_rlf[u] = True
            best = np.argmax(self.l3[u])
            # MRO taxonomy (TS 38.300): too-early / wrong-cell (RLF shortly after HO),
            # too-late (RLF before/while preparing HO, re-establishment in another cell)
            recent = (self.t - self.last_ho_t[u]) < c.t_early
            too_late = (best != self.serv[u]) or (self.prep_target[u] >= 0)
            if recent or too_late:
                self.stats["hof"] += 1
                ev_hof[u] = True
                kind = "early" if recent else "late"
                self.stats[kind] = self.stats.get(kind, 0) + 1
            self.prep_target[u] = -1
            self.prev_serv[u] = self.serv[u]
            self.serv[u] = best
            self.last_ho_t[u] = self.t
            self.outage_until[u] = self.t + c.t_reest
            ev_int[u] = c.t_reest
            self.below_t[u] = 0.0
        if rlf.any():
            self._update_radio()

        in_out = self.outage_until > self.t
        thr = np.where(in_out, 0.0, self.thr)
        self.stats["thr_sum"] += thr.sum(); self.stats["thr_n"] += U
        self.stats["outage_steps"] += in_out.sum()
        self.stats["int_time"] += ev_int.sum()
        self.stats["res_prb_time"] += self.res.sum() * c.dt
        self.stats["ue_time"] += U * c.dt
        return dict(ho=ev_ho, hof=ev_hof, pp=ev_pp, rlf=ev_rlf, intr=ev_int, thr=thr)

    def summary(self):
        s = self.stats
        ue_s = s["ue_time"]
        lat = np.array(s["ho_lat"]) if s["ho_lat"] else np.array([0.0])
        return dict(
            ho_rate=s["ho"] / ue_s,                          # HO / UE / s
            hof_ratio=s["hof"] / max(s["ho"], 1),
            hof_per_min=s["hof"] / ue_s * 60,
            rlf_per_min=s["rlf"] / ue_s * 60,
            pp_ratio=s["pp"] / max(s["ho"], 1),
            adm_rej=s["adm_rej"] / ue_s * 60,
            ho_latency_ms=lat.mean() * 1e3,
            interruption_ms_per_s=s["int_time"] / ue_s * 1e3,
            thr_mbps=s["thr_sum"] / max(s["thr_n"], 1),
            outage=s["outage_steps"] / max(s["thr_n"], 1),
            res_overhead=s["res_prb_time"] / (self.C * self.cfg.n_prb * ue_s / self.cfg.n_ue),
        )
