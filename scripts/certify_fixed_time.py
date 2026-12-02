"""Certified no-spillback demand levels for the validation-tuned fixed-time plan (g = 24 s).

For each symmetric mean demand lambda (both approaches) and demand uncertainty +/-eps, with the
saturation rate allowed to be up to 3% lower, compute the certified worst-case source queue
(traffic_cps/certify.py) and the largest lambda whose bound stays within the 45-vehicle limit.
Fluid model, constant-profile demand; see the module docstring for what is and is not covered.

    python scripts/certify_fixed_time.py [--output outputs/certification]
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from traffic_cps.certify import certify, fixed_time_schedule  # noqa: E402
from traffic_cps.core import TrafficConfig  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894"]   # fixed series order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(ROOT / "outputs/certification"))
    ap.add_argument("--green", type=int, default=24)
    ap.add_argument("--sat-drop", type=float, default=0.03)
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    base = TrafficConfig()
    lams = np.round(np.arange(0.15, 0.4801, 0.005), 3)
    epss = [0.0, 0.05, 0.10]
    horizons = [base.horizon, 1800]
    rows = []
    for H in horizons:
        cfg = replace(base, horizon=H)
        served = fixed_time_schedule(cfg, args.green, H)
        for eps in epss:
            for lam in lams:
                c = certify(served, [lam * (1 - eps)] * 2, [lam * (1 + eps)] * 2, cfg,
                            sat_lo=cfg.saturation_rate * (1 - args.sat_drop), sat_hi=cfg.saturation_rate)
                rows.append(dict(horizon_s=H, eps=eps, lam=lam, max_queue_hi=float(c.max_queue_hi.max()),
                                 spill_robustness=c.spill_robustness, cost_lo=c.cost_lo, cost_hi=c.cost_hi))
    df = pd.DataFrame(rows)
    df.to_csv(out / "fixed_time_certificate.csv", index=False)

    cycle = 2 * (args.green + base.yellow + base.all_red)
    cap_share = base.saturation_rate * args.green / cycle
    lines = [f"# Certified no-spillback demand, fixed-time g = {args.green} s\n\n",
             f"Cycle {cycle} s; long-run service per approach about {cap_share:.3f} veh/s "
             f"(saturation x green share). Saturation may be {args.sat_drop:.0%} lower. "
             f"Limit: source queue <= {base.boundary_queue_limit:g} vehicles.\n\n",
             "| horizon (s) | demand uncertainty | largest certified demand (veh/s per approach) |\n",
             "|---|---|---|\n"]
    for H in horizons:
        for eps in epss:
            sub = df[(df.horizon_s == H) & (df.eps == eps) & (df.spill_robustness >= 0)]
            best = f"{sub.lam.max():.3f}" if len(sub) else "none in grid"
            lines.append(f"| {H} | ±{eps:.0%} | {best} |\n")
    lines.append("\nOver 300 s the road itself (22.5 vehicles per approach) absorbs much of the excess, so the "
                 "certified level sits far above the long-run service rate; over 30 minutes it approaches it.\n")
    (out / "summary.md").write_text("".join(lines))
    print("".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, H in zip(axes, horizons, strict=True):
        for j, eps in enumerate(epss):
            sub = df[(df.horizon_s == H) & (df.eps == eps)]
            ax.plot(sub.lam, sub.max_queue_hi, color=COLORS[j], lw=1.6, label=f"±{eps:.0%} demand")
        ax.axhline(base.boundary_queue_limit, color="#666666", lw=1, ls="--")
        ax.text(0.152, base.boundary_queue_limit + 2, "spillback limit", color="#666666", fontsize=8)
        ax.axvline(cap_share, color="#c2c2c2", lw=1, ls=":")
        ax.set_title(f"Horizon {H // 60} min" if H >= 60 else f"Horizon {H} s", loc="left", fontsize=10)
        ax.set_xlabel("mean demand per approach (veh/s)")
        ax.set_ylim(0, 3 * base.boundary_queue_limit)
        ax.grid(color="#e7e7e7", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("certified worst-case source queue (veh)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Fixed-time g = {args.green} s: certified worst-case queue (dotted: long-run service rate)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fixed_time_certificate.png", dpi=200, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
