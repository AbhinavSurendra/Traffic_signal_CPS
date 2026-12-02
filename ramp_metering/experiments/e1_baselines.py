"""E1 (deliverable D1): baseline controllers on the toy line, three demand levels.

Question: which existing controllers satisfy the storage spec, the recovery
spec, or both, and at what cost in total time spent?

    python experiments/e1_baselines.py [--config configs/toy_line.yaml] [--scales 0.95 1.0 1.05]

Writes results/E1_baselines/{summary.csv, summary.md, spacetime.png, ramp_queue.png}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from srm import Network, Scenario
from srm.controllers import ALINEA, NoControl, NominalLPMPC
from srm.metrics import summarize
from srm.plotting import INK2, REFERENCE, SEQ_BLUE, SERIES, apply_style
from srm.sim import simulate

ROOT = Path(__file__).resolve().parents[1]


def controllers():
    return [NoControl(), ALINEA(), ALINEA(override=True), ALINEA(queue_mgmt=True),
            NominalLPMPC(storage=True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "toy_line.yaml"))
    ap.add_argument("--scales", type=float, nargs="+", default=[0.95, 1.0, 1.05])
    ap.add_argument("--out", default=str(ROOT / "results" / "E1_baselines"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(Path(args.config).read_text())
    net = Network.from_config(cfg)
    tau = int(round(cfg["scenario"]["recovery_tau_min"] * 60 / cfg["dt_s"]))

    rows, trajs = [], {}
    for scale in args.scales:
        sc = Scenario.from_config(net, cfg["scenario"], demand_scale=scale)
        for c in controllers():
            tr = simulate(sc, c)
            s = summarize(net, tr, tau)
            rows.append({"demand_scale": scale, "controller": c.name, **s})
            if scale == 1.0:
                trajs[c.name] = tr
            print(f"scale {scale:.2f}  {c.name:28s} TTS {s['TTS_veh_h']:7.1f}  "
                  f"storage {s['rho_storage_veh']:7.1f}  recovery {s['rho_recovery_veh']:7.1f}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    cols = ["demand_scale", "controller", "TTS_veh_h", "ramp_delay_veh_h", "spillback_veh_h",
            "max_queue_over_storage", "rho_storage_veh", "rho_recovery_veh"]
    md = df[cols].round(2).to_markdown(index=False)
    (out / "summary.md").write_text(
        "# E1 baselines (toy line)\n\nRobustness in vehicles: >= 0 means the spec holds with that "
        "margin. Storage spec: every ramp queue <= storage. Recovery spec: all cells back below "
        f"critical within {cfg['scenario']['recovery_tau_min']} min of incident clearance.\n\n" + md + "\n")

    if trajs:
        _plot(net, trajs, out)
    print(f"wrote {out}")


def _plot(net, trajs, out):
    apply_style()
    names = list(trajs)
    # Space-time diagrams, small multiples, shared scale
    fig, axes = plt.subplots(1, len(names), figsize=(2.3 * len(names), 3.1), sharey=True)
    vmax = 3.5
    for ax, name in zip(axes, names, strict=True):
        tr = trajs[name]
        t_min = np.arange(len(tr["n"])) * tr["dt_h"] * 60
        im = ax.imshow((tr["n"] / net.n_crit).T, aspect="auto", origin="lower", cmap=SEQ_BLUE,
                       vmin=0, vmax=vmax, extent=[t_min[0], t_min[-1], -0.5, net.n_cells - 0.5],
                       interpolation="nearest")
        ax.set_title(name, fontsize=8.5)
        ax.set_xlabel("time (min)")
        ax.grid(False)
    axes[0].set_ylabel("cell (upstream → downstream)")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("vehicles / critical", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle("Density relative to critical, demand scale 1.0 (values above 1 = congested)",
                 x=0.01, y=1.06, ha="left", fontsize=10)
    fig.savefig(out / "spacetime.png")
    plt.close(fig)

    # Ramp queues vs storage, one panel per ramp
    ramps = list(net.ramp_cells)
    fig, axes = plt.subplots(1, len(ramps), figsize=(4.2 * len(ramps), 3.2), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, i in zip(axes, ramps, strict=True):
        for j, name in enumerate(names):
            tr = trajs[name]
            t_min = np.arange(len(tr["q"])) * tr["dt_h"] * 60
            ax.plot(t_min, tr["q"][:, i], color=SERIES[j], label=name)
        ax.axhline(net.ramp_storage[i], color=REFERENCE, lw=1, ls="--")
        ax.text(1, net.ramp_storage[i], " storage", color=INK2, va="bottom", fontsize=8)
        ax.set_title(f"On-ramp at cell {i}")
        ax.set_xlabel("time (min)")
        ax.set_ylabel("queue (veh)")
        top = max(3 * net.ramp_storage[i], 10)
        ax.set_ylim(0, top)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Ramp queues (y-axis capped at 3× storage)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 0.0))
    fig.savefig(out / "ramp_queue.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
