#!/usr/bin/env python3
"""Paired bootstrap on the held-out same-seed traffic cases.

Uses (profile, seed) matched cases, and outputs descriptive percentiles rather
than statistical guarantees. Does not retrain the policy or modify simulator data.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(metrics: pd.DataFrame, nboot: int = 10000, seed: int = 513):
    needed = {"policy", "seed", "profile", "total_vehicle_seconds"}
    if not needed.issubset(metrics):
        raise ValueError(f"Missing required columns: {sorted(needed - set(metrics))}")
    wide = metrics.pivot(index=["profile", "seed"], columns="policy", values="total_vehicle_seconds")
    if not {"Double-DQN", "Fixed-time", "Max-pressure"}.issubset(wide.columns):
        raise ValueError("Expected Double-DQN, Fixed-time, and Max-pressure policy rows")
    if wide.isna().any().any():
        raise ValueError("All comparisons must have matched profile/seed cases")
    rng = np.random.default_rng(seed)
    results = {}
    for baseline in ("Fixed-time", "Max-pressure"):
        base = wide[baseline].to_numpy(dtype=float)
        rl = wide["Double-DQN"].to_numpy(dtype=float)
        difference = rl - base
        n = len(difference)
        idx = rng.integers(0, n, size=(nboot, n))
        boot = difference[idx].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        results[baseline] = {
            "mean_difference_vehsec": float(difference.mean()),
            "bootstrap_ci_low": float(lo),
            "bootstrap_ci_high": float(hi),
            "wins": int(np.count_nonzero(difference < 0.0)),
            "n": n,
            "percent_improvement": float(100 * (-difference.mean()) / base.mean()),
        }
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", type=Path, default=Path("outputs/final/episode_metrics.csv"))
    p.add_argument("--output", type=Path, default=Path("outputs/reproduced/paired_bootstrap.json"))
    p.add_argument("--nboot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=513)
    args = p.parse_args()
    result = summarize(pd.read_csv(args.metrics), args.nboot, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
