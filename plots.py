import json, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.linewidth": 0.7,
                     "axes.spines.top": False, "axes.spines.right": False})
M = ["A3", "A3-MRO", "CHO", "Pred-CHO", "Reactive-DDQN", "UAP-DRL", "PHR-DRL-C2", "DQN-tuned CHO"]
COL = {"A3": "#bdbdbd", "A3-MRO": "#8c8c8c", "CHO": "#5a5a5a", "Pred-CHO": "#f4a582", "PHR-DRL-C2": "#f768a1", "DQN-tuned CHO": "#b2182b", "Reactive-DDQN": "#9ecae1", "UAP-DRL": "#2166ac"}
HAT = {"A3": "", "A3-MRO": "//", "CHO": "..", "Pred-CHO": "xx", "PHR-DRL-C2": "--", "DQN-tuned CHO": "", "Reactive-DDQN": "\\\\", "UAP-DRL": ""}


def grouped(ax, r, key, ylabel, scale=1.0, logy=False):
    sps = list(r[M[0]].keys())
    x = np.arange(len(sps)); w = 0.105
    for i, m in enumerate(M):
        mu = np.array([r[m][s][key][0] for s in sps]) * scale
        ci = np.array([r[m][s][key][1] for s in sps]) * scale
        ax.bar(x + (i - 3.5) * w, mu, w, yerr=ci, color=COL[m], hatch=HAT[m], edgecolor="k", lw=0.4,
               error_kw=dict(lw=0.6, capsize=1.5), label={"UAP-DRL": "PHR-DRL (end-to-end)", "PHR-DRL-C2": "PHR-DRL-C-F (forecast)", "DQN-tuned CHO": "PHR-DRL-C (proposed)"}.get(m, m))
    ax.set_xticks(x); ax.set_xticklabels([str(s) for s in sps]); ax.set_xlabel("UE speed (km/h)"); ax.set_ylabel(ylabel)
    if logy:
        ax.set_ylim(bottom=0)
    ax.grid(axis="y", lw=0.3, alpha=0.6)


if sys.argv[1] == "main":
    r = json.load(open("results/main.json"))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0))
    grouped(axs[0, 0], r, "hof_per_min", "HOF rate (per UE-min)", logy=True)
    grouped(axs[0, 1], r, "thr_mbps", "Mean UE throughput (Mbps)")
    axs[0, 1].set_ylim(7, 10.6)
    grouped(axs[1, 0], r, "pp_ratio", "Ping-pong ratio (%)", scale=100)
    grouped(axs[1, 1], r, "interruption_ms_per_s", "Interruption (ms per UE-s)")
    for a, t in zip(axs.flat, "abcd"):
        a.set_title(f"({t})", loc="left", fontsize=9)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=4, fontsize=7, frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig("figs/Fig4_main_comparison.png", dpi=300); plt.close(fig)

if sys.argv[1] == "conv":
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for tag, c, lab in [("UAP-DRL", "#2166ac", "PHR-DRL"), ("Reactive-DDQN", "#9ecae1", "Reactive-DDQN"),
                        ("wo_Lagrangian", "#d6604d", "w/o Lagrangian")]:
        try:
            h = json.load(open(f"models/{tag}_s0_hist.json"))
        except FileNotFoundError:
            continue
        ep = np.array([x["ep"] for x in h]); thr = np.array([x["thr_mbps"] for x in h])
        k = 10; sm = np.convolve(thr, np.ones(k) / k, mode="valid")
        axs[0].plot(ep[k - 1:], sm, c=c, lw=1.1, label=lab)
        g = [(x["ep"], x["greedy_hof"], x["lam"]) for x in h if "greedy_hof" in x]
        if g:
            g = np.array(g)
            axs[1].plot(g[:, 0], g[:, 1], "o-", c=c, ms=2.5, lw=0.9, label=lab)
            axs[2].plot(g[:, 0], g[:, 2], "o-", c=c, ms=2.5, lw=0.9, label=lab)
    axs[1].axhline(0.2, c="k", ls="--", lw=0.7); axs[1].text(70, 0.24, "budget ε_HOF", fontsize=7)
    axs[0].set_xlabel("Training episode"); axs[0].set_ylabel("Throughput (Mbps), 10-ep avg")
    axs[1].set_xlabel("Training episode"); axs[1].set_ylabel("Greedy HOF (per UE-min)")
    axs[2].set_xlabel("Training episode"); axs[2].set_ylabel("Lagrange multiplier λ")
    axs[0].legend(fontsize=6.5, frameon=False)
    for a, t in zip(axs, "abc"):
        a.set_title(f"({t})", loc="left", fontsize=9); a.grid(lw=0.3, alpha=0.6)
    fig.tight_layout(); fig.savefig("figs/Fig5_convergence.png", dpi=300); plt.close(fig)
print("ok")

if sys.argv[1] == "robust":
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    rp = json.load(open("results/robust_pos.json")); rm = json.load(open("results/robust_map.json"))
    g = lambda r, k, key: r[k]["60"][key]
    pn = [3.0, 10.0, 20.0]; me = [0.0, 3.0, 6.0, 9.0]
    sty = {"UAP-DRL": ("#2166ac", "o", "PHR-DRL"), "wo_uncertainty": ("#92c5de", "s", "w/o uncertainty input"),
           "wo_anchoring": ("#d6604d", "D", "w/o anchoring"), "CHO": ("#5a5a5a", "^", "CHO")}
    for tag in ["UAP-DRL", "wo_uncertainty", "CHO"]:
        c, mk, lab = sty[tag]
        y = [g(rp, f"{tag}@{p}", "hof_per_min") for p in pn]
        axs[0].errorbar(pn, [v[0] for v in y], [v[1] for v in y], c=c, marker=mk, ms=3.5, lw=1, capsize=2, label=lab)
    for tag in ["UAP-DRL", "wo_uncertainty", "wo_anchoring"]:
        c, mk, lab = sty[tag]
        y = [g(rm, f"{tag}@{p}", "hof_per_min") for p in me]
        axs[1].errorbar(me, [v[0] for v in y], [v[1] for v in y], c=c, marker=mk, ms=3.5, lw=1, capsize=2, label=lab)
        y = [g(rm, f"{tag}@{p}", "pp_ratio") for p in me]
        axs[2].errorbar(me, [100 * v[0] for v in y], [100 * v[1] for v in y], c=c, marker=mk, ms=3.5, lw=1, capsize=2, label=lab)
    axs[0].set_xlabel("Positioning error σ_p (m)"); axs[0].set_ylabel("HOF rate (per UE-min)")
    axs[1].set_xlabel("Radio-map error (dB)"); axs[1].set_ylabel("HOF rate (per UE-min)")
    axs[2].set_xlabel("Radio-map error (dB)"); axs[2].set_ylabel("Ping-pong ratio (%)")
    axs[0].legend(fontsize=6.3, frameon=False, loc="upper left", ncol=1); axs[1].legend(fontsize=6.3, frameon=False, loc="upper left")
    for a, t in zip(axs, "abc"):
        a.set_title(f"({t})", loc="left", fontsize=9); a.grid(lw=0.3, alpha=0.6); a.set_ylim(bottom=0)
    axs[0].set_ylim(0, 0.34)
    fig.tight_layout(); fig.savefig("figs/Fig6_robustness.png", dpi=300); plt.close(fig)
