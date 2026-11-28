"""Figures 2 and 3 of the IETE JR version (PHR-DRL-C timing and architecture)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "serif", "font.size": 8})
DPI = 600

# ---------------- Figure 2: time view, reactive A3 vs CHO vs PHR-DRL-C
fig, ax = plt.subplots(figsize=(7.0, 2.9)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.55); ax.axis("off")
def seg(y, x0, x1, t, fc, fs=6.2):
    ax.add_patch(FancyBboxPatch((x0, y), x1 - x0, 0.46, boxstyle="square,pad=0", fc=fc, ec="0.3", lw=0.6))
    ax.text((x0 + x1) / 2, y + 0.23, t, ha="center", va="center", fontsize=fs)
ax.text(0.0, 3.30, "(a) Reactive A3: trigger after the serving link degrades", fontsize=7.2, weight="bold")
seg(2.72, 0.3, 3.5, "A3 entry + fixed TTT\n(serving link degrading)", "#fde3c8")
seg(2.72, 3.5, 4.5, "HO\nprep", "#e2e2e2")
seg(2.72, 4.5, 6.7, "Interruption: contention-\nbased RACH + retries", "#f6b9b9")
seg(2.72, 6.7, 9.7, "Connected to target", "#d7ecd9")
ax.text(0.0, 2.27, "(b) CHO: early preparation, fixed execution margin and TTT for all users", fontsize=7.2, weight="bold")
seg(1.69, 0.3, 1.5, "Prepare at\n+1 dB, 40 ms", "#fff1c9")
seg(1.69, 1.5, 3.9, "Wait: fixed margin 3 dB,\nTTT 80 ms (same for all UEs)", "#eeeeee")
seg(1.69, 3.9, 4.6, "CF", "#f6b9b9")
seg(1.69, 4.6, 9.7, "Connected; too late at high speed, ping-pong at low speed", "#d7ecd9")
ax.text(0.0, 1.24, "(c) PHR-DRL-C: early preparation, execution condition learned per user every 100 ms", fontsize=7.2, weight="bold")
seg(0.66, 0.3, 1.5, "Prepare and\nreserve PRBs", "#fff1c9")
seg(0.66, 1.5, 3.3, "Execute at learned\n$(\\Delta_u, T_u)$ for this UE", "#dde7f7")
seg(0.66, 3.3, 4.0, "CF", "#f6b9b9")
seg(0.66, 4.0, 9.7, "Connected; return to the previous cell needs extra margin $\\Delta_{\\rm ret}$ for $T_{\\rm PP}$", "#d7ecd9")
ax.annotate("", xy=(9.85, 0.38), xytext=(0.25, 0.38), arrowprops=dict(arrowstyle="-|>", lw=0.8))
ax.text(9.88, 0.33, "t", fontsize=8)
fig.savefig("figs/Fig2_timing.png", dpi=DPI, bbox_inches="tight"); plt.close(fig)

# ---------------- Figure 3: functional architecture of PHR-DRL-C
def box(ax, x, y, w, h, t, fc="#eef3fb", ec="#33507a", fs=6.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arr(ax, a, b, c="0.25", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=c, lw=0.9, ls=ls))

fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 5.0); ax.axis("off")
ax.add_patch(FancyBboxPatch((0.1, 3.95), 9.8, 0.98, boxstyle="round,pad=0.02", fc="#f7f7f7", ec="0.6", lw=0.6))
ax.text(0.22, 4.74, "Radio access network (ultra-dense small cells)", fontsize=6.8, color="0.3")
box(ax, 0.3, 4.03, 2.1, 0.6, "UE: RSRP measurement\nreports (and position)")
box(ax, 2.75, 4.03, 2.1, 0.6, "Serving gNB:\nCHO configuration (RRC)")
box(ax, 5.2, 4.03, 2.1, 0.6, "Target gNB: reserved\nPRBs, contention-free")
box(ax, 7.65, 4.03, 2.1, 0.6, "Neighbour gNBs:\nload reports")
ax.text(0.22, 3.62, "Near-real-time controller (O-RAN xApp): proposed PHR-DRL-C", fontsize=6.8, color="0.3")
box(ax, 0.3, 2.45, 2.0, 0.8, "L3 filter (k = 4)\ninput $X = F$ (measured)")
box(ax, 0.3, 1.2, 2.0, 0.85, "Optional forecast\n$X = \\mu(t+H)$\n(PHR-DRL-C-F)", fc="#ffffff", ec="0.5")
box(ax, 2.6, 1.85, 2.1, 1.4, "State $s_u(t)$\nL3 levels, trend,\nload, reservation,\nspeed, time since HO,\nSINR", fc="#fff6e6", ec="#a06a00")
box(ax, 4.95, 1.85, 2.2, 1.4, "Constrained double DQN\n(shared by all UEs), every\n100 ms outputs $(\\Delta_u, T_u)$:\n$\\Delta_u \\in \\{1,2,3,5\\}$ dB\n$T_u \\in \\{40,160,320\\}$ ms", fc="#e9f6ec", ec="#2d7a3e", fs=6.3)
box(ax, 7.45, 1.85, 2.4, 1.4, "CHO rule (every 20 ms)\nprepare, reserve at +1 dB\nexecute at $\\Delta_u$ for $T_u$\nreturn to previous cell:\nextra $\\Delta_{\\rm ret}$ = 3 dB", fc="#eef3fb", ec="#33507a", fs=6.3)
box(ax, 4.95, 0.2, 2.2, 1.0, "Reward and dual updates\n$\\lambda$ (failure budget)\n$\\lambda_{\\rm PP}$ (ping-pong budget)", fc="#fbeaea", ec="#a03030")
arr(ax, (1.3, 4.03), (1.3, 3.25))
arr(ax, (2.3, 2.85), (2.6, 2.75)); arr(ax, (2.3, 1.62), (2.6, 2.1), c="0.5", ls="--")
arr(ax, (1.3, 2.45), (1.3, 2.05), c="0.5", ls="--")
arr(ax, (4.7, 2.55), (4.95, 2.55)); arr(ax, (7.15, 2.55), (7.45, 2.55))
arr(ax, (8.2, 3.25), (4.4, 4.03), c="#33507a"); arr(ax, (8.9, 3.25), (6.6, 4.03), c="#33507a")
arr(ax, (8.4, 4.03), (4.3, 3.25), c="0.5")
arr(ax, (6.05, 1.2), (6.05, 1.85), c="#a03030")
ax.plot([9.85, 9.85], [3.95, 0.7], c="#a03030", lw=0.8, ls="--"); arr(ax, (9.85, 0.7), (7.15, 0.7), c="#a03030", ls="--")
ax.text(8.55, 0.82, "HOF, PP, interruption,\nthroughput, reservation", fontsize=5.6, color="#a03030", ha="center", va="bottom")
fig.savefig("figs/Fig3_architecture.png", dpi=DPI, bbox_inches="tight"); plt.close(fig)
print("ok")
