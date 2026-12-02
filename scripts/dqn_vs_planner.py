#!/usr/bin/env python3
"""Seed-averaged DQN variants (seed_study.py) against the exact planner (spatial_value.py), 150 m road.

Per held-out case, the mean over the 10 training seeds of each variant is compared with
MPC-full and MPC-stopped; intervals resample test seeds (both profiles together).
Writes outputs/investigation/spatial_value/dqn_vs_planner.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

INV = Path(__file__).resolve().parents[1] / "outputs/investigation"


def main():
    sv = pd.read_csv(INV / "spatial_value/episodes.csv")
    sv = sv[sv.n_cells == 10]
    w = sv.pivot_table(index=["profile", "seed"], columns="policy", values="total_vehicle_seconds")
    ss = pd.read_csv(INV / "seed_study/episodes.csv")
    rng = np.random.default_rng(513)
    out = {}
    for v in ("original", "no_rate_obs", "bootstrap_truncation"):
        m = ss[ss.variant == v].groupby(["profile", "seed"]).total_vehicle_seconds.mean().loc[w.index]
        for ref in ("MPC-full", "MPC-stopped"):
            d = m - w[ref]
            seeds = d.index.get_level_values(1).to_numpy(); u = np.unique(seeds)
            per = np.array([d[seeds == s].mean() for s in u])
            b = per[rng.integers(0, len(u), (20000, len(u)))].mean(axis=1)
            out[f"{v} (10-seed mean) - {ref}"] = dict(mean=round(float(d.mean()), 1), percent=round(float(100 * d.mean() / w[ref].mean()), 1),
                                                      ci95_seed_cluster=[round(float(x), 1) for x in np.percentile(b, [2.5, 97.5])],
                                                      wins=int((d < 0).sum()), n=len(d))
    (INV / "spatial_value/dqn_vs_planner.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
