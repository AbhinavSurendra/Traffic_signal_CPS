"""E2 (deliverable D3): soundness and tightness of the embedding and the estimator.

1. Tube vs sampled trajectories (soundness, visual).
2. Tube width vs prediction horizon for several uncertainty levels (tightness).
3. Interval estimator width over a run for three sensor layouts (feedback closes the tube).

    python experiments/e2_embedding.py [--out results/E2_embedding]

Writes results/E2_embedding/{tube.png, width_vs_horizon.png, estimator_width.png, summary.md}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from srm import Network, ParamBox, Scenario
from srm.ctm import step
from srm.embedding import reach_tube
from srm.estimation import IntervalStateEstimator
from srm.plotting import BAND, INK2, SERIES, apply_style

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "results" / "E2_embedding"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs" / "toy_line.yaml").read_text())
    net = Network.from_config(cfg)
    sc = Scenario.from_config(net, cfg["scenario"])
    apply_style()
    rng = np.random.default_rng(0)
    lines = ["# E2 embedding and estimator\n"]

    # ---- 1. tube vs samples ------------------------------------------------
    H, k0, rel = 60, 300, 0.05
    box = ParamBox.around(net.nominal, rel=rel, beta_abs=0.02)
    u_seq = np.tile(net.ramp_capacity * 0.4, (H, 1))
    d_lo = [(0.97 * sc.d_ramp[k], 0.97 * sc.d_up[k]) for k in range(k0, k0 + H)]
    d_hi = [(1.03 * sc.d_ramp[k], 1.03 * sc.d_up[k]) for k in range(k0, k0 + H)]
    x0 = net.join(net.n_crit * 0.9, np.where(net.has_ramp, 10.0, 0.0), 5.0)
    lo, hi = reach_tube(net, x0, x0, box, u_seq, d_lo, d_hi)
    samples, inside = [], True
    for _ in range(100):
        x, traj = x0.copy(), [x0.copy()]
        p = box.sample(rng)                      # unknown but constant parameters
        a = rng.random()                         # constant demand bias inside the band
        for k in range(H):
            x, _ = step(net, x, p, u_seq[k],
                        (1 - a) * d_lo[k][0] + a * d_hi[k][0], (1 - a) * d_lo[k][1] + a * d_hi[k][1])
            traj.append(x.copy())
        traj = np.array(traj)
        inside &= bool(np.all(traj >= lo - 1e-7) and np.all(traj <= hi + 1e-7))
        samples.append(traj)
    samples = np.array(samples)
    t = np.arange(H + 1) * net.dt_h * 60
    cell, ramp = 5, net.n_cells + 5
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
    for ax, idx, title, unit in [(axes[0], cell, f"Cell {cell} (merge before the bottleneck)", "vehicles"),
                                 (axes[1], ramp, "On-ramp queue at cell 5", "queue (veh)")]:
        ax.fill_between(t, lo[:, idx], hi[:, idx], color=BAND, lw=0, label="embedding bounds")
        for s in samples[:40]:
            ax.plot(t, s[:, idx], color=SERIES[0], lw=0.6, alpha=0.35)
        ax.plot([], [], color=SERIES[0], lw=0.8, label="sampled trajectories")
        ax.set_title(title)
        ax.set_xlabel("minutes ahead")
        ax.set_ylabel(unit)
    axes[0].legend(loc="upper left")
    fig.suptitle(f"Every sampled trajectory stays inside the bounds (±{rel:.0%} parameters, "
                 "±3% demand, both constant per run)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "tube.png")
    plt.close(fig)
    lines.append(f"* Tube soundness, 100 samples over {H * net.dt_h * 60:.0f} min: "
                 f"{'all inside' if inside else 'VIOLATION'}.\n")

    # ---- 2. width vs horizon -----------------------------------------------
    H2 = 240
    u2 = np.tile(net.ramp_capacity * 0.4, (H2, 1))
    d2_lo = [(0.97 * sc.d_ramp[k], 0.97 * sc.d_up[k]) for k in range(k0, k0 + H2)]
    d2_hi = [(1.03 * sc.d_ramp[k], 1.03 * sc.d_up[k]) for k in range(k0, k0 + H2)]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    t2 = np.arange(H2 + 1) * net.dt_h * 60
    for j, r in enumerate([0.0, 0.02, 0.05, 0.10]):
        b = ParamBox.around(net.nominal, rel=r, beta_abs=r / 3)
        l2, h2 = reach_tube(net, x0, x0, b, u2, d2_lo, d2_hi)
        width = (h2 - l2)[:, :net.n_cells].max(axis=1)
        ax.plot(t2, width, color=SERIES[j])
        ax.text(t2[-1] + 0.5, width[-1], f"±{r:.0%}" if r > 0 else "demand only",
                color=INK2, va="center", fontsize=8)
        lines.append(f"* Width after 5 / 20 min with ±{r:.0%} parameters: "
                     f"{width[30]:.1f} / {width[120]:.1f} veh (critical = {net.n_crit[0]:.1f} veh).\n")
    ax.axvline(5, color=INK2, lw=0.8, ls=":")
    ax.text(5.3, ax.get_ylim()[1] * 0.92, "5-min MPC horizon", color=INK2, fontsize=8)
    ax.set_xlim(0, t2[-1] + 9)
    ax.set_xlabel("prediction horizon (min)")
    ax.set_ylabel("widest cell interval (veh)")
    ax.set_title("Open-loop bounds widen fast near the bottleneck", loc="left")
    fig.tight_layout()
    fig.savefig(out / "width_vs_horizon.png")
    plt.close(fig)

    # ---- 3. estimator width for sensor layouts ------------------------------
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    layouts = {"cells 0,3,5,7": [0, 3, 5, 7], "cells 0,2,4,6,7": [0, 2, 4, 6, 7],
               "all cells": list(range(net.n_cells))}
    for j, (label, sensors) in enumerate(layouts.items()):
        rng = np.random.default_rng(1)
        b = ParamBox.around(net.nominal, rel=0.05, beta_abs=0.02)
        p_true = b.sample(rng)
        x = net.zero_state()
        est = IntervalStateEstimator(net, b, x, x, sensors, eps_n=1.0)
        u = net.ramp_capacity * 0.5
        widths = []
        for k in range(sc.T):
            d = (sc.d_ramp[k], sc.d_up[k])
            x, _ = step(net, x, p_true, u, *d)
            est.predict(u, (0.97 * d[0], 0.97 * d[1]), (1.03 * d[0], 1.03 * d[1]))
            n, q, _ = net.split(x)
            est.update(n[sensors] + rng.uniform(-1, 1, len(sensors)), q)
            widths.append((est.hi - est.lo)[:net.n_cells].max())
        tt = np.arange(1, sc.T + 1) * net.dt_h * 60
        ax.plot(tt, widths, color=SERIES[j], label=label)
        lines.append(f"* Estimator, sensors at {label}: widest interval max {max(widths):.1f}, "
                     f"median {np.median(widths):.1f} veh.\n")
    ax.set_xlabel("time (min)")
    ax.set_ylabel("widest cell interval (veh)")
    ax.set_title("Where the sensors sit matters more than how many", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "estimator_width.png")
    plt.close(fig)

    (out / "summary.md").write_text("".join(lines))
    print("".join(lines))


if __name__ == "__main__":
    main()
