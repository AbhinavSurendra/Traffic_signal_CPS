#!/usr/bin/env python3
"""Figures for INVESTIGATION.md (reads outputs/investigation/*)."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INV = ROOT / "outputs/investigation"
FIG = INV / "figures"
INK, GREY, C1, C2, C3, C4 = "#222222", "#8a8a8a", "#2a6fdb", "#e07b39", "#3a9d5d", "#8e5cc7"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def platoon():
    G = pd.read_csv(INV / "platoon_rule/case_G.csv")
    R = pd.read_csv(INV / "platoon_rule/case_R.csv")
    S = json.loads((INV / "platoon_rule/summary.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    # (a) exact boundary vs formula
    b = pd.DataFrame(S["boundaries_G"]).dropna(subset=["tau_star_exact"])
    for (n, lam), mk, col in (((40, 0.0), "o", C1), ((40, 0.22), "s", C2), ((10, 0.0), "^", C3), ((10, 0.22), "v", C4)):
        q = b[(b.n_cells == n) & (b.lam_A == lam)]
        ax[0].plot(q.tau_star_theory, q.tau_star_exact, mk, color=col, ms=6, mfc="none" if n == 10 else col,
                   label=f"{15 * n} m road, {'no' if lam == 0 else 'with'} background arrivals")
    t = np.linspace(0, 10.5, 50)
    ax[0].plot(t, t, color=GREY, lw=0.8); ax[0].plot(t, np.ceil(t), color=GREY, lw=0.8, ls=":")
    ax[0].set(xlabel="τ* from the delay balance  n_A(2L + (g_min − n_B/μ)⁺)/(n_A + n_B)  [s]",
              ylabel="exact CTM boundary: first platoon delay\nat which switching now is optimal [s]")
    ax[0].set_title("(a) Green-side platoon: the exact optimum follows\nthe delay balance (dotted: ceiling, 1 s grid)", loc="left")
    ax[0].legend(frameon=False, fontsize=7.5)
    # (b) example delta(tau) curves, 600 m road, background arrivals
    for (nA, nB), col in (((1, 4), C1), ((2, 4), C2), ((4, 4), C3), ((2, 12), C4)):
        q = G[(G.n_cells == 40) & (G.lam_A > 0) & (G.n_A == nA) & (G.n_B == nB) & (G.tau <= 20)].sort_values("tau")
        ax[1].plot(q.tau, q.delta, "-o", color=col, ms=3, lw=1.5, label=f"n_A = {nA}, n_B = {nB}")
        ax[1].plot(q.tau, q.delta_queue_view, "--", color=col, lw=1)
    ax[1].axhline(0, color=INK, lw=0.8)
    ax[1].set(xlabel="delay τ until the green approach's platoon reaches the stop line [s]",
              ylabel="Q(switch) − Q(keep)  [vehicle-s]   (< 0: switch)")
    ax[1].set_title("(b) Same counts, different positions: full state (solid)\nvs queue-only view (dashed), 600 m road", loc="left")
    ax[1].legend(frameon=False, fontsize=7.5)
    # (c) red-side platoon
    for nB, col in ((2, C1), (4, C2), (8, C3)):
        q = R[(R.n_cells == 40) & (R.lam_A > 0) & (R.n_A == 0) & (R.n_B == nB)].sort_values("tau")
        ax[2].plot(q.tau, q.delta, "-o", color=col, ms=3, lw=1.5, label=f"n_B = {nB} in a platoon")
        ax[2].plot(q.tau, q.delta_queue_view, "--", color=col, lw=1)
    ax[2].axhline(0, color=INK, lw=0.8); ax[2].axvline(5, color=GREY, lw=0.8, ls=":")
    ax[2].text(5.4, ax[2].get_ylim()[0] * 0.55, "L = 5 s", color=GREY, fontsize=8)
    ax[2].set(xlabel="delay τ_B until the red approach's platoon arrives [s]", ylabel="Q(switch) − Q(keep)  [vehicle-s]")
    ax[2].set_title("(c) Red-side platoon, empty green approach: switch\nonly within L of its arrival (dashed: queue view)", loc="left")
    ax[2].legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "fig1_platoon_rule.png", dpi=170); plt.close(fig)


def spatial():
    S = json.loads((INV / "spatial_value/summary.json").read_text())
    L = S["lengths"]
    pols = ["Fixed-time", "Max-pressure", "MPC-stopline", "MPC-uniform", "MPC-stopped", "MPC-full", "Double-DQN"]
    cols = [GREY, C2, "#c4c4c4", "#c9a24a", C4, C1, C3]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    ns = sorted(L, key=int)
    w = 0.12
    for i, (p, c) in enumerate(zip(pols, cols)):
        x = [j + (i - 3) * w for j in range(len(ns)) if p in L[ns[j]]["mean_vehicle_seconds"]]
        y = [L[n]["mean_vehicle_seconds"][p] for n in ns if p in L[n]["mean_vehicle_seconds"]]
        ax[0].bar(x, y, w * 0.92, color=c, label=p)
    ax[0].set_xticks(range(len(ns))); ax[0].set_xticklabels([f"{15 * int(n)} m" for n in ns])
    ax[0].set(xlabel="road length", ylabel="mean total vehicle-seconds (24 held-out cases)")
    ax[0].set_title("(a) Closed-loop cost by controller and road length", loc="left")
    ax[0].legend(frameon=False, fontsize=7.2, ncol=2)
    pairs = [("MPC-full - MPC-stopped", C4, "full state − stopped-queue view (same planner)"),
             ("MPC-full - MPC-stopline", "#9a9a9a", "full state − all vehicles at stop line"),
             ("MPC-stopped - Max-pressure", C2, "stopped-queue planner − max-pressure"),
             ("Double-DQN - MPC-full", C3, "committed DQN − full-state planner (150 m)")]
    for k, (key, c, lab) in enumerate(pairs):
        xs, ys, lo, hi = [], [], [], []
        for j, n in enumerate(ns):
            if key in L[n]["paired"]:
                d = L[n]["paired"][key]
                xs.append(j + (k - 1.5) * 0.15); ys.append(d["percent"])
                base = d["mean"] / d["percent"] * 100 if d["percent"] else np.nan
                lo.append(100 * d["ci95_seed_cluster"][0] / base); hi.append(100 * d["ci95_seed_cluster"][1] / base)
        ys, lo, hi = np.array(ys), np.array(lo), np.array(hi)
        ax[1].errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="o", color=c, capsize=3, label=lab)
    ax[1].axhline(0, color=INK, lw=0.8)
    ax[1].set_xticks(range(len(ns))); ax[1].set_xticklabels([f"{15 * int(n)} m" for n in ns])
    ax[1].set(xlabel="road length", ylabel="paired difference [% of the second controller]")
    ax[1].set_title("(b) Paired differences (seed-cluster bootstrap 95%)", loc="left")
    ax[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "fig2_spatial_value.png", dpi=170); plt.close(fig)


def seeds():
    S = json.loads((INV / "seed_study/summary.json").read_text())
    fig, ax = plt.subplots(figsize=(7.5, 4))
    names = ["original", "no_rate_obs", "bootstrap_truncation", "committed"]
    labels = ["as committed\n(rates observed)", "rate features\nzeroed", "bootstrap at\ntime limit", "committed\ncheckpoint"]
    for i, (v, c) in enumerate(zip(names, [C1, C2, C3, INK])):
        q = S["variants"][v]
        y = [d["minus_mp"] for d in q["per_seed"].values()]
        ax.plot(i + np.linspace(-0.12, 0.12, len(y)) if len(y) > 1 else [i], y, "o", color=c, ms=5, alpha=0.8)
        if q["ci95_fresh_run"]:
            ax.errorbar(i + 0.25, q["mean_minus_mp"], yerr=[[q["mean_minus_mp"] - q["ci95_fresh_run"][0]], [q["ci95_fresh_run"][1] - q["mean_minus_mp"]]],
                        fmt="D", color=c, capsize=3)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("DQN − max-pressure  [vehicle-s per case]")
    ax.set_title("Per training seed (dots) and expected fresh run (diamond, hierarchical 95%)", loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig3_seed_study.png", dpi=170); plt.close(fig)


def bellman():
    o = pd.read_csv(INV / "bellman/delta_original.csv", index_col=0)
    e = pd.read_csv(INV / "bellman/delta_exact.csv", index_col=0)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    vmax = float(max(abs(o.to_numpy()).max(), abs(e.to_numpy()).max()))
    for a, d, t in ((ax[0], o, "(a) as reported: queues rounded to whole vehicles\n(red-phase arrivals rounded away)"),
                    (ax[1], e, "(b) exact queues")):
        q = d.columns.astype(float)
        im = a.imshow(d.to_numpy(), origin="lower", extent=[q[0] - 1, q[-1] + 1, q[0] - 1, q[-1] + 1], cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
        a.contour(q, d.index.astype(float), d.to_numpy(), levels=[0], colors=INK, linewidths=1.2)
        a.set(xlabel="queue A [veh], A green", title=t)
    ax[0].set_ylabel("queue B [veh], B red")
    fig.colorbar(im, ax=ax, label="Q(switch) − Q(keep) [vehicle-s]")
    fig.savefig(FIG / "fig4_reduced_bellman.png", dpi=170, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    import sys
    which = sys.argv[1:] or ["platoon", "spatial", "seeds", "bellman"]
    for w in which:
        globals()[w]()
        print("made", w)
