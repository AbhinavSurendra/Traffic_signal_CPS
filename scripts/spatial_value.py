#!/usr/bin/env python3
"""Closed-loop value of spatial information, and how the learned policy compares with the exact planner.

Policies on the held-out cases (seeds 2101-2112 x {variable, wave}, 300 s), for
road lengths of 10, 20 and 40 cells (150, 300, 600 m):

  Fixed-time, Max-pressure  re-tuned on validation seeds 1101-1106 for each length
                            (same candidate sets and protocol as run_experiments.py);
  MPC-full                  exact CTM planner (traffic_cps.planner) re-planned every
                            second, horizon 60 s, later switch times on a 2 s grid,
                            current arrival rate held constant (the information the
                            DQN observes);
  MPC-stopline              the same planner with every vehicle on the road packed against the
                            stop line (matched count, positions discarded);
  MPC-uniform               the same planner with each road's vehicles spread evenly;
  MPC-stopped               the same planner seeing only vehicles in congested cells (what a
                            stop-line queue detector, or max-pressure, sees);
  Double-DQN                the committed checkpoint (10 cells only).

Then, on the states visited by max-pressure at 10 cells, the first actions of the
controllers are compared state by state.

Writes outputs/investigation/spatial_value/{episodes.csv, tuning.csv, agreement.csv, summary.json}.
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
from traffic_cps.planner import CTMPlanner  # noqa: E402
from traffic_cps.policies import FixedTime, MaxPressure  # noqa: E402

OUT = ROOT / "outputs/investigation/spatial_value"
TEST = [(p, s) for p in ("variable", "wave") for s in range(2101, 2113)]
VALID = [(p, s) for p in ("variable", "wave") for s in range(1101, 1107)]
FIXED = [12, 16, 20, 24, 30, 36]
PRESSURE = [0, 1, 2, 3, 5, 8, 12]


def make_policy(spec):
    kind, arg = spec
    if kind == "fixed":
        return FixedTime(arg)
    if kind == "pressure":
        return MaxPressure(arg)
    if kind == "mpc":
        return CTMPlanner(**arg)
    if kind == "dqn":
        import torch
        torch.set_num_threads(1)
        from traffic_cps.rl import load_dqn
        return load_dqn(ROOT / "outputs/final/dqn.pt", TrafficConfig())
    raise ValueError(kind)


def episode(job):
    n_cells, name, spec, profile, seed = job
    cfg = TrafficConfig(n_cells=n_cells)
    rec, _ = rollout(make_policy(spec), cfg, seed=seed, profile=profile)
    rec.update(policy=name, n_cells=n_cells)
    return rec


def agreement(job):
    """Actions of MP, DQN, MPC-full and MPC-queue at the legal decision states visited by MP."""
    import torch
    torch.set_num_threads(1)
    profile, seed, margin, H, grid = job
    from traffic_cps.core import CTMIntersection
    cfg = TrafficConfig()
    env = CTMIntersection(cfg); env.reset(seed=seed, profile=profile)
    mp_, dqn = MaxPressure(margin), make_policy(("dqn", None))
    planners = {"mpc_full": CTMPlanner(horizon=H, grid=grid)}
    planners.update({f"mpc_{v}": CTMPlanner(horizon=H, grid=grid, aggregate=v) for v in ("stopline", "uniform", "stopped")})
    rows = []
    while env.t < cfg.horizon:
        legal = env.signal.legal_actions()
        a_mp = mp_.act(env)
        if legal.all():
            g = env.signal.green_approach
            veh = env.density.sum(axis=1) * cfg.dx
            moving = (env.density * (env.density <= cfg.critical_density + 1e-12)).sum(axis=1) * cfg.dx
            r = dict(profile=profile, seed=seed, t=env.t, green=g, elapsed=env.signal.elapsed,
                     veh_green=veh[g], veh_red=veh[1 - g], moving_green=moving[g], moving_red=moving[1 - g],
                     src_green=env.source_queue[g], src_red=env.source_queue[1 - g], mp=a_mp, dqn=dqn.act(env))
            for k, pl in planners.items():
                qk, qs = pl.q_values(env)
                r[k] = int(qs < qk - 1e-9)
                r[f"delta_{k[4:]}"] = qs - qk
            rows.append(r)
        env.step(a_mp)
    return rows


def boot_ci(d, seeds, n=20000, rng=np.random.default_rng(513)):
    """Percentile interval of the mean paired difference, resampling seeds (both profiles together)."""
    u = np.unique(seeds)
    per = np.array([d[seeds == s].mean() for s in u])
    b = per[rng.integers(0, len(u), (n, len(u)))].mean(axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cells", default="10,20,40")
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--grid", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cells = [int(c) for c in a.cells.split(",")]
    with mp.Pool(a.workers) as pool:
        # 1. tune the baselines per road length on validation seeds
        tj = [(n, f"fixed g={g}", ("fixed", g), p, s) for n in cells for g in FIXED for p, s in VALID]
        tj += [(n, f"pressure m={m}", ("pressure", m), p, s) for n in cells for m in PRESSURE for p, s in VALID]
        tune = pd.DataFrame(pool.map(episode, tj, chunksize=8))
        tune.to_csv(OUT / "tuning.csv", index=False)
        best = {}
        for n in cells:
            sc = tune[tune.n_cells == n].groupby("policy").total_vehicle_seconds.mean()
            f = sc[[i for i in sc.index if i.startswith("fixed")]].idxmin()
            m = sc[[i for i in sc.index if i.startswith("pressure")]].idxmin()
            best[n] = (int(f.split("=")[1]), int(m.split("=")[1]))
        print("validation-selected (fixed g, pressure margin):", best, flush=True)
        # 2. held-out evaluation
        mpc = dict(horizon=a.horizon, grid=a.grid)
        jobs = []
        for n in cells:
            specs = {"Fixed-time": ("fixed", best[n][0]), "Max-pressure": ("pressure", best[n][1]),
                     "MPC-full": ("mpc", mpc), "MPC-stopline": ("mpc", dict(mpc, aggregate="stopline")),
                     "MPC-uniform": ("mpc", dict(mpc, aggregate="uniform")), "MPC-stopped": ("mpc", dict(mpc, aggregate="stopped"))}
            if n == 10:
                specs["Double-DQN"] = ("dqn", None)
                specs["MPC-full H90"] = ("mpc", dict(horizon=90, grid=4))
            jobs += [(n, name, spec, p, s) for name, spec in specs.items() for p, s in TEST]
        ep = pd.DataFrame(pool.map(episode, jobs, chunksize=1))
        ep.to_csv(OUT / "episodes.csv", index=False)
        # 3. state-by-state agreement along max-pressure trajectories (10 cells)
        ag = pd.DataFrame([r for rows in pool.map(agreement, [(p, s, best[10][1], a.horizon, a.grid) for p, s in TEST]) for r in rows]) \
            if 10 in cells else pd.DataFrame()
        ag.to_csv(OUT / "agreement.csv", index=False)

    summ = dict(selected_baselines={str(n): dict(fixed_green_s=best[n][0], pressure_margin=best[n][1]) for n in cells},
                mpc=dict(horizon_s=a.horizon, later_switch_grid_s=a.grid, forecast="current rate held constant"), lengths={})
    for n in cells:
        e = ep[ep.n_cells == n]
        w = e.pivot_table(index=["profile", "seed"], columns="policy", values="total_vehicle_seconds")
        seeds = w.index.get_level_values(1).to_numpy()
        res = dict(mean_vehicle_seconds={k: round(float(v), 1) for k, v in w.mean().items()},
                   service_window_satisfaction={k: float(v) for k, v in e.groupby("policy").service_window_sat.mean().items()},
                   queue_capacity_satisfaction={k: float(v) for k, v in e.groupby("policy").boundary_queue_sat.mean().items()},
                   paired={})
        for x, y in [("MPC-full", "MPC-stopline"), ("MPC-full", "MPC-uniform"), ("MPC-full", "MPC-stopped"),
                     ("MPC-full", "Max-pressure"), ("MPC-stopped", "Max-pressure"), ("MPC-stopline", "Max-pressure"),
                     ("Double-DQN", "MPC-full"), ("Double-DQN", "Max-pressure"), ("MPC-full H90", "MPC-full")]:
            if x in w and y in w:
                d = (w[x] - w[y]).to_numpy()
                res["paired"][f"{x} - {y}"] = dict(mean=round(float(d.mean()), 1), ci95_seed_cluster=[round(v, 1) for v in boot_ci(d, seeds)],
                                                   percent=round(float(100 * d.mean() / w[y].mean()), 2), wins=int((d < 0).sum()), n=len(d))
        summ["lengths"][str(n)] = res
    if len(ag):
        cols = ["mpc_full", "mpc_stopline", "mpc_uniform", "mpc_stopped", "mp", "dqn"]
        agree = {f"{x} vs {y}": round(float((ag[x] == ag[y]).mean()), 3) for i, x in enumerate(cols) for y in cols[i + 1:]}
        flips = {}
        for v in ("stopline", "uniform", "stopped"):
            f = ag[ag.mpc_full != ag[f"mpc_{v}"]]
            flips[v] = dict(n=len(f), fraction=round(len(f) / len(ag), 3),
                            full_switches_view_keeps=int((f.mpc_full == 1).sum()),
                            median_moving_vehicles_on_green_approach=round(float(f.moving_green.median()), 2) if len(f) else None)
        summ["agreement_10_cells"] = dict(decision_states=len(ag), agreement=agree, full_vs_view_flips=flips,
                                          median_moving_vehicles_on_green_approach_all=round(float(ag.moving_green.median()), 2),
                                          switch_fraction={c: round(float(ag[c].mean()), 3) for c in cols})
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
