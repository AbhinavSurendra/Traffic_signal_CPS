"""Figures for the SUMO cross-check (reads outputs/sumo_crosscheck/, reruns one traced episode).

    python scripts/sumo_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from sumo_crosscheck import CFG, OUT, policies  # noqa: E402
from sumo_bridge.plant import SumoIntersection  # noqa: E402

INK2, GRID = "#3A4655", "#D5DBE1"
GREEN, AMBER, BLUE, GREY, ORANGE = "#2E8B57", "#D99A00", "#2A6F8E", "#8A95A1", "#B8532F"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0})
PHASE_COL = {0: GREEN, 1: AMBER, 2: GREY, 3: BLUE, 4: AMBER, 5: GREY}


def phase_band(ax, trace, y0, h):
    t = [r["t"] for r in trace]; ph = [r["phase"] for r in trace]; s = 0
    for i in range(1, len(ph) + 1):
        if i == len(ph) or ph[i] != ph[s]:
            ax.add_patch(Rectangle((t[s], y0), (t[i - 1] + 1) - t[s], h, color=PHASE_COL[ph[s]], lw=0))
            s = i


def trajectories(seed=2101, profile="variable"):
    sim = SumoIntersection(OUT / "net_fig", CFG, label="fig")
    r = sim.run(policies()["Double-DQN"](), "Double-DQN", seed, profile, keep_trace=True)
    fig = plt.figure(figsize=(8, 3.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.12], hspace=0.25, left=0.09, right=0.99, top=0.9, bottom=0.13)
    road = CFG.n_cells * CFG.dx
    for k, name in enumerate(["Road A", "Road B"]):
        ax = fig.add_subplot(gs[k])
        paths = {}
        for row in r.trace:
            for v, (kk, d) in row["positions"].items():
                if kk == k:
                    paths.setdefault(v, ([], []))
                    paths[v][0].append(row["t"]); paths[v][1].append(d)
        for ts, ds in paths.values():
            ax.plot(ts, ds, color=[ORANGE, BLUE][k], lw=0.7, alpha=0.85)
        ax.set_xlim(0, CFG.horizon); ax.set_ylim(0, road)
        ax.set_ylabel(f"{name}\nm to stop line", fontsize=8)
        ax.set_yticks([0, 75, 150]); ax.grid(axis="y", color=GRID, lw=0.5)
        if k == 0: ax.set_xticks([])
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axp = fig.add_subplot(gs[2]); phase_band(axp, r.trace, 0, 1); axp.set_xlim(0, CFG.horizon); axp.set_ylim(0, 1)
    axp.axis("off")
    fig.text(0.54, 0.02, "time [s]   ·   band: green = A served, blue = B served, amber = yellow, grey = all-red",
             ha="center", fontsize=8, color=INK2)
    fig.suptitle(f"SUMO vehicle trajectories under the committed Double DQN (held-out seed {seed}, {profile} demand)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.savefig(OUT / "fig_sumo_trajectories.png", dpi=250); plt.close(fig)


def comparison():
    s = json.loads((OUT / "summary.json").read_text())
    pol = ["Fixed-time", "Max-pressure", "Double-DQN"]
    m = s["mean_vehicle_seconds"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.35))
    ax = axes[0]; x = np.arange(3); w = 0.36
    for j, (sim_, col, lab) in enumerate([("ctm", GREY, "CTM (group model)"), ("sumo", BLUE, "SUMO microsimulation")]):
        vals = [m[sim_][p] for p in pol]
        ax.bar(x + (j - 0.5) * w, vals, w, color=col, label=lab)
        for xi, v in zip(x, vals):
            ax.text(xi + (j - 0.5) * w, v + 60, f"{v:,.0f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels(pol, fontsize=8.5); ax.set_ylabel("mean vehicle-seconds / episode")
    ax.legend(frameon=False, fontsize=8, loc="upper right"); ax.set_ylim(0, 6500)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_title("24 held-out episodes, identical arrivals", loc="left", fontsize=9.5, fontweight="bold")
    ax = axes[1]
    d = s["dqn_minus_baseline"]
    labs = [("ctm", "Fixed-time"), ("sumo", "Fixed-time"), ("ctm", "Max-pressure"), ("sumo", "Max-pressure")]
    for i, (sim_, b) in enumerate(labs):
        e = d[f"{sim_}: DQN - {b}"]
        ax.errorbar(e["percent"], i, xerr=[[100 * (e["mean"] - e["ci95"][0]) / m[sim_][b] / 1],
                                          [100 * (e["ci95"][1] - e["mean"]) / m[sim_][b]]],
                    fmt="o", color=GREY if sim_ == "ctm" else BLUE, capsize=3, ms=5)
        ax.text(1.2, i, f"{e['percent']:+.1f}%".replace("-", "\u2212"),
                ha="left", va="center", fontsize=7.5, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8); ax.set_xlim(-20, 6)
    ax.set_yticks(range(4)); ax.set_yticklabels([f"vs {b}\n({'CTM' if s_ == 'ctm' else 'SUMO'})" for s_, b in labs],
                                                fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("DQN cost change, % (95% CI)")
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_title("Does the DQN's advantage survive?", loc="left", fontsize=9.5, fontweight="bold")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.17)
    fig.savefig(OUT / "fig_sumo_comparison.png", dpi=250); fig.savefig(OUT / "fig_sumo_comparison.pdf"); plt.close(fig)


if __name__ == "__main__":
    comparison()
    trajectories()
    print("wrote", OUT / "fig_sumo_comparison.png", OUT / "fig_sumo_trajectories.png")
