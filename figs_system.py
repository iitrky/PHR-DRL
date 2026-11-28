import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, FancyArrowPatch
from udn_env import UDNEnv, Config
from agents import KalmanPredictor

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.8})

# ---------------- Fig 1: network scenario (top view) from the actual simulator
env = UDNEnv(Config(), seed=5000, speed_kmh=60); env.reset()
xs = np.linspace(0, 500, 201)
X, Y = np.meshgrid(xs, xs)
P = np.stack([X.ravel(), Y.ravel()], 1)
R = env.rsrp_at(P)
best = R.argmax(1).reshape(X.shape)
fig, ax = plt.subplots(figsize=(3.6, 3.4))
ax.imshow(best % 10, extent=(0, 500, 0, 500), origin="lower", cmap="Pastel1", alpha=0.85, interpolation="nearest")
ax.contour(X, Y, best, levels=np.arange(env.C + 1) - 0.5, colors="0.5", linewidths=0.35)
ax.scatter(env.bs[:, 0], env.bs[:, 1], marker="^", s=22, c="k", label="Small-cell gNB", zorder=3)
# one UE trajectory
u = 0
traj = []
kf = KalmanPredictor(env.cfg.n_ue, env.cfg.dt, env.cfg.pos_noise)
for k in range(400):
    env.step(); traj.append(env.pos[u].copy())
    kf.update(env.pos + env.rng.normal(0, 3, env.pos.shape))
traj = np.array(traj)
ax.plot(traj[:, 0], traj[:, 1], "-", c="tab:blue", lw=1.2, label="UE trajectory")
ph, sx, sy = kf.predict(0.5)
ax.add_patch(Ellipse(ph[u], 6 * sx[u], 6 * sy[u], fc="tab:orange", alpha=0.35, ec="tab:orange", lw=0.8))
ax.plot(*ph[u], "o", c="tab:orange", ms=4, label="Predicted position (t+H), 3σ")
s = env.serv[u]
d = np.linalg.norm(env.bs - ph[u], axis=1); d[s] = 1e9; tg = d.argmin()
ax.annotate("", xy=env.bs[s], xytext=traj[-1], arrowprops=dict(arrowstyle="-", color="tab:green", lw=1.2))
ax.annotate("", xy=env.bs[tg], xytext=traj[-1], arrowprops=dict(arrowstyle="-", color="tab:red", lw=1.0, ls="--"))
ax.plot([], [], c="tab:green", label="Serving link"); ax.plot([], [], c="tab:red", ls="--", label="Reserved target (PRBs)")
ax.set_xlim(0, 500); ax.set_ylim(0, 500); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax.legend(loc="upper left", fontsize=6.2, framealpha=0.9)
fig.tight_layout(); fig.savefig("figs/Fig1_scenario.png", dpi=300); plt.close(fig)

# ---------------- Fig 2: framework architecture
def box(ax, x, y, w, h, t, fc="#eef3fb", ec="#33507a", fs=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, weight="bold" if bold else None)

def arr(ax, a, b, c="0.25", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=c, lw=0.9, ls=ls))

fig, ax = plt.subplots(figsize=(7.2, 3.3)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6); ax.axis("off")
ax.add_patch(FancyBboxPatch((0.1, 3.55), 9.8, 0.95, boxstyle="round,pad=0.02", fc="#f7f7f7", ec="0.6", lw=0.6))
ax.text(0.2, 4.36, "Radio access network (ultra-dense small cells, Xn)", fontsize=7, color="0.3")
box(ax, 0.3, 3.65, 2.0, 0.6, "UE: RSRP reports\n+ position fixes")
box(ax, 2.7, 3.65, 2.1, 0.6, "Serving gNB\n(HO prep, admission)")
box(ax, 5.2, 3.65, 2.4, 0.6, "Target gNB\n(reserved PRBs, CF-RACH)")
box(ax, 8.0, 3.65, 1.8, 0.6, "Neighbour gNBs\n(load reports)")
ax.text(0.2, 3.32, "Near-RT controller (proposed PHR-DRL)", fontsize=7, color="0.3")
box(ax, 0.7, 2.2, 1.6, 0.75, "L3 filter\n(k = 4)")
box(ax, 0.7, 1.1, 1.6, 0.75, "Kalman mobility\npredictor (CV)")
box(ax, 2.7, 1.1, 2.0, 0.75, "Sigma-point RSRP\nforecast (mean, σ)\nat t + H")
box(ax, 2.7, 2.2, 2.0, 0.75, "Candidate set\n(top-K by forecast)")
box(ax, 5.1, 1.6, 2.0, 1.0, "State s_u(t)\nL3, forecast, σ,\nload, reservation,\nspeed, SINR", fc="#fff6e6", ec="#a06a00")
box(ax, 7.7, 1.6, 2.1, 1.0, "Double DQN\nwith action mask\nQ(s, a), |A| = 7", fc="#e9f6ec", ec="#2d7a3e")
box(ax, 7.7, 0.2, 2.1, 0.9, "Reward and\nLagrangian update\nof λ (HOF budget)", fc="#fbeaea", ec="#a03030")
box(ax, 4.5, 2.85, 3.1, 0.42, "Action: stay | HO to c_k | reserve at c_k", fc="#ffffff", ec="0.3", fs=6.3)
arr(ax, (1.5, 3.65), (1.5, 2.95))
ax.plot([0.45, 0.45], [3.65, 1.47], c="0.25", lw=0.9); arr(ax, (0.45, 1.47), (0.7, 1.47))
arr(ax, (2.3, 1.47), (2.7, 1.47)); arr(ax, (3.7, 1.85), (3.7, 2.2)); arr(ax, (2.3, 2.57), (2.7, 2.57))
arr(ax, (4.7, 2.4), (5.1, 2.3)); arr(ax, (4.7, 1.47), (5.1, 1.85)); arr(ax, (8.5, 3.65), (7.1, 2.5))
arr(ax, (7.1, 2.1), (7.7, 2.1)); arr(ax, (8.0, 2.6), (7.4, 2.95))
arr(ax, (8.75, 1.1), (8.75, 1.6), c="#a03030")
arr(ax, (5.0, 3.27), (4.5, 3.65), c="#33507a"); arr(ax, (6.3, 3.27), (6.3, 3.65), c="#33507a")
ax.plot([9.85, 9.85], [3.6, 0.65], c="#a03030", lw=0.8, ls="--"); arr(ax, (9.85, 0.65), (9.8, 0.65), c="#a03030")
ax.text(9.92, 2.0, "HOF, PP, interruption, throughput", rotation=90, fontsize=6, color="#a03030", va="center")
plt.close(fig)  # Fig. 3 of the paper is drawn by figs_iete.py

# ---------------- Fig 3: timing view, reactive vs proactive
fig, ax = plt.subplots(figsize=(7.0, 2.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 2.6); ax.axis("off")
def seg(y, x0, x1, t, fc):
    ax.add_patch(FancyBboxPatch((x0, y), x1 - x0, 0.42, boxstyle="square,pad=0", fc=fc, ec="0.3", lw=0.6))
    ax.text((x0 + x1) / 2, y + 0.21, t, ha="center", va="center", fontsize=5.8)
ax.text(0, 2.25, "(a) Reactive A3", fontsize=7.5, weight="bold")
seg(1.65, 0.6, 3.6, "A3 entry + TTT\n(serving link degrading)", "#fde3c8")
seg(1.65, 3.6, 4.6, "HO\nprep", "#e2e2e2")
seg(1.65, 4.6, 6.8, "Interruption\nCB-RACH + retx", "#f6b9b9")
seg(1.65, 6.8, 9.6, "Connected to target", "#d7ecd9")
ax.text(0, 1.2, "(b) Proactive PHR-DRL", fontsize=7.5, weight="bold")
seg(0.6, 0.6, 2.1, "Forecast\nat t+H", "#dde7f7")
seg(0.6, 2.1, 3.1, "Reserve\nPRBs", "#fff1c9")
seg(0.6, 3.1, 4.1, "HO\nprep", "#e2e2e2")
seg(0.6, 4.1, 4.8, "CF", "#f6b9b9")
seg(0.6, 4.8, 9.6, "Connected to target earlier\n(admission guaranteed)", "#d7ecd9")
ax.annotate("", xy=(9.8, 0.35), xytext=(0.5, 0.35), arrowprops=dict(arrowstyle="-|>", lw=0.8))
ax.text(9.85, 0.3, "t", fontsize=8)
plt.close(fig)  # Fig. 2 of the paper is drawn by figs_iete.py
print("ok")
