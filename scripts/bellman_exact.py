#!/usr/bin/env python3
"""Reduced two-queue Bellman map: original whole-vehicle rounding vs exact queues.

Same grid, state (A green for 8 reduced steps = 16 s) and horizon (11 steps of 2 s =
22 s) as outputs/final/03_bellman_switching_map.png, plus the exact switching
boundary for horizons 22-90 s on a 0.5-vehicle grid.

Writes outputs/investigation/bellman/{delta_original.csv, delta_exact.csv, horizon_boundary.csv}.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from traffic_cps.bellman import BellmanSwitch, ReducedConfig  # noqa: E402

OUT = ROOT / "outputs/investigation/bellman"


def grid_map(bin_width):
    b = BellmanSwitch(ReducedConfig(bin_width=bin_width), horizon=11)
    q = np.arange(0, 19, 2)
    return pd.DataFrame([[b.delta(float(qa), float(qb), phase=0, age=8) for qa in q] for qb in q], index=q, columns=q)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    orig, exact = grid_map(1.0), grid_map(None)
    orig.to_csv(OUT / "delta_original.csv", index_label="queue_B")
    exact.to_csv(OUT / "delta_exact.csv", index_label="queue_B")
    rows = []
    qa = np.arange(0, 8.5, 0.5)
    for h in (11, 20, 30, 45):
        b = BellmanSwitch(ReducedConfig(), horizon=h)
        for qb in (2, 4, 6, 10, 14, 18):
            d = np.array([b.delta(float(x), float(qb), phase=0, age=8) for x in qa])
            sw = qa[d < 0]
            rows.append(dict(horizon_s=2 * h, queue_B=qb, largest_green_queue_switching=float(sw.max()) if len(sw) else None))
    hb = pd.DataFrame(rows)
    hb.to_csv(OUT / "horizon_boundary.csv", index=False)
    print("preferred action changes on the report grid:", int(((orig < 0) != (exact < 0)).to_numpy().sum()), "of", orig.size)
    print("max |delta change| %.1f vehicle-seconds" % float((orig - exact).abs().to_numpy().max()))
    print(hb.pivot(index="queue_B", columns="horizon_s", values="largest_green_queue_switching"))


if __name__ == "__main__":
    main()
