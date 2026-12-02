#!/usr/bin/env python3
"""Training-seed uncertainty and two ablations of the DQN result.

Variants (180 episodes x 300 s each, training seeds 513-522, the report's settings):
  original              as committed (true current rate observed; time limit treated as terminal);
  no_rate_obs           the two rate features zeroed (the information the baselines have);
  bootstrap_truncation  bootstrap kept at the time limit (continuing-task target).
Each checkpoint, and the committed one, is evaluated on the held-out cases
(seeds 2101-2112 x {variable, wave}) against the validation-selected baselines of
the report (fixed-time 24 s, max-pressure margin 8).

Uncertainty for a fresh training run: hierarchical bootstrap, resampling training
seeds and then test seeds (both profiles of a seed together).

Writes outputs/investigation/seed_study/{episodes.csv, training.csv, summary.json} and
checkpoints in outputs/investigation/seed_study/ckpt/.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from traffic_cps.core import TrafficConfig  # noqa: E402
from traffic_cps.evaluation import rollout  # noqa: E402
from traffic_cps.policies import FixedTime, MaxPressure  # noqa: E402

OUT = ROOT / "outputs/investigation/seed_study"
TEST = [(p, s) for p in ("variable", "wave") for s in range(2101, 2113)]
VARIANTS = {"original": dict(observe_rates=True, bootstrap_truncation=False),
            "no_rate_obs": dict(observe_rates=False, bootstrap_truncation=False),
            "bootstrap_truncation": dict(observe_rates=True, bootstrap_truncation=True)}


def train(job):
    import torch
    torch.set_num_threads(1)
    from traffic_cps.rl import train_dqn
    variant, seed, episodes = job
    v = VARIANTS[variant]
    cfg = TrafficConfig(horizon=300, observe_rates=v["observe_rates"])
    path = OUT / "ckpt" / f"{variant}_s{seed}.pt"
    _, logs = train_dqn(cfg, episodes=episodes, seed=seed, outfile=str(path), episode_horizon=300,
                        bootstrap_truncation=v["bootstrap_truncation"])
    return [dict(l, variant=variant, train_seed=seed) for l in logs]


def evaluate(job):
    import torch
    torch.set_num_threads(1)
    from traffic_cps.rl import load_dqn
    variant, seed, path = job
    observe = VARIANTS.get(variant, VARIANTS["original"])["observe_rates"]
    cfg = TrafficConfig(horizon=300, observe_rates=observe)
    pol = load_dqn(path, cfg)
    out = []
    for p, s in TEST:
        rec, _ = rollout(pol, cfg, seed=s, profile=p)
        out.append(dict(variant=variant, train_seed=seed, profile=p, seed=s, total_vehicle_seconds=rec["total_vehicle_seconds"],
                        throughput=rec["throughput_vehicles"], switches=rec["switches"], service_window_sat=rec["service_window_sat"]))
    return out


def hier_boot(d, n=20000, rng=np.random.default_rng(513)):
    """d: array (train_seeds, test_seeds) of per-test-seed mean differences."""
    T, S = d.shape
    ti = rng.integers(0, T, (n, T)); si = rng.integers(0, S, (n, S))
    b = np.array([d[ti[k]][:, si[k]].mean() for k in range(n)])
    return [round(float(np.percentile(b, 2.5)), 1), round(float(np.percentile(b, 97.5)), 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="513-522")
    ap.add_argument("--episodes", type=int, default=180)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True)
    with mp.Pool(a.workers) as pool:
        logs = pool.map(train, [(v, s, a.episodes) for v in VARIANTS for s in seeds], chunksize=1)
        pd.DataFrame([r for l in logs for r in l]).to_csv(OUT / "training.csv", index=False)
        jobs = [(v, s, OUT / "ckpt" / f"{v}_s{s}.pt") for v in VARIANTS for s in seeds]
        jobs.append(("committed", 513, ROOT / "outputs/final/dqn.pt"))
        ev = [r for rows in pool.map(evaluate, jobs, chunksize=1) for r in rows]
    cfg = TrafficConfig(horizon=300)
    for name, pol in (("Max-pressure", MaxPressure(8)), ("Fixed-time", FixedTime(24))):
        for p, s in TEST:
            rec, _ = rollout(pol, cfg, seed=s, profile=p)
            ev.append(dict(variant=name, train_seed=-1, profile=p, seed=s, total_vehicle_seconds=rec["total_vehicle_seconds"],
                           throughput=rec["throughput_vehicles"], switches=rec["switches"], service_window_sat=rec["service_window_sat"]))
    ev = pd.DataFrame(ev)
    ev.to_csv(OUT / "episodes.csv", index=False)

    base = ev[ev.variant == "Max-pressure"].set_index(["profile", "seed"]).total_vehicle_seconds
    fixed = ev[ev.variant == "Fixed-time"].set_index(["profile", "seed"]).total_vehicle_seconds
    summ = dict(training_seeds=seeds, episodes=a.episodes, baselines=dict(max_pressure=round(float(base.mean()), 1),
                                                                          fixed_time=round(float(fixed.mean()), 1)), variants={})
    for v in list(VARIANTS) + ["committed"]:
        e = ev[ev.variant == v]
        per_seed, mats = {}, []
        for ts, g in e.groupby("train_seed"):
            x = g.set_index(["profile", "seed"]).total_vehicle_seconds
            diff = (x - base.loc[x.index])
            per_seed[int(ts)] = dict(mean=round(float(x.mean()), 1), minus_mp=round(float(diff.mean()), 1),
                                     percent_vs_mp=round(float(100 * diff.mean() / base.mean()), 2),
                                     minus_fixed=round(float((x - fixed.loc[x.index]).mean()), 1))
            mats.append(diff.groupby(level=1).mean().to_numpy())
        d = np.array(mats)
        m = np.array([q["minus_mp"] for q in per_seed.values()])
        summ["variants"][v] = dict(per_seed=per_seed, mean_minus_mp=round(float(m.mean()), 1), sd_over_seeds=round(float(m.std(ddof=1)), 1) if len(m) > 1 else None,
                                   range=[round(float(m.min()), 1), round(float(m.max()), 1)], seeds_beating_mp=int((m < 0).sum()), n_seeds=len(m),
                                   percent_vs_mp=round(float(100 * m.mean() / base.mean()), 2),
                                   ci95_fresh_run=hier_boot(d) if len(m) > 1 else None,
                                   service_window_satisfaction=float(e.service_window_sat.mean()))
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_seed"} for k, v in summ["variants"].items()}, indent=1))
    print("baselines", summ["baselines"])


if __name__ == "__main__":
    main()
