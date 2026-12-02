#!/usr/bin/env python3
"""Matched-count counterfactuals: when does vehicle position change the optimal switch?

Exact first-action values (traffic_cps.planner, deterministic arrivals, 1 s switch
grid, horizon H) for states that have the same vehicles per approach but different
positions, against the same planner given the queue-only view (vehicles packed
against the stop line).

Case G (platoon on the green approach): A is green (elapsed 8 s) with an empty stop
line and n_A vehicles in a free-flow platoon whose front is k cells upstream; at
CFL = 1 a free-flow platoon moves exactly one cell per second, so it reaches the
stop line after tau = k s. B (red) has a standing queue of n_B vehicles. A two-phase
delay balance with lost time L = yellow + all-red, saturation mu and minimum green
g_min predicts switching now is better than waiting for the platoon iff

    tau > tau* = n_A (2L + (g_min - n_B / mu)^+) / (n_A + n_B).

The queue-only view puts the platoon at the stop line (tau = 0) and never switches
(exhaustive service).

Case R (platoon on the red approach): A green and empty, B's n_B vehicles in a
platoon arriving after tau_B. Prediction: request the switch only when
tau_B <= L (lead the arrival by the lost time); the queue-only view switches at once.

Writes outputs/investigation/platoon_rule/{case_G,case_R}.csv and summary.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from traffic_cps.core import CTMIntersection, TrafficConfig  # noqa: E402
from traffic_cps.planner import CTMPlanner  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs/investigation/platoon_rule"


def place_platoon(cfg, n, k):
    """n vehicles at critical density (free flow at capacity), front k cells upstream of the stop-line cell."""
    rho = np.zeros(cfg.n_cells)
    per = cfg.critical_density * cfg.dx
    c, rem = cfg.n_cells - 1 - k, float(n)
    while rem > 1e-12:
        if c < 0:
            return None
        put = min(rem, per)
        rho[c] = put / cfg.dx
        rem -= put
        c -= 1
    return rho


def place_queue(cfg, n):
    rho = np.zeros(cfg.n_cells)
    cap = cfg.jam_density * cfg.dx
    c, rem = cfg.n_cells - 1, float(n)
    while rem > 1e-12:
        put = min(rem, cap)
        rho[c] = put / cfg.dx
        rem -= put
        c -= 1
    return rho


def make_env(cfg, lam, rhoA, rhoB, elapsed=8):
    env = CTMIntersection(cfg)
    env.reset(seed=0, demand=list(lam), profile="constant")
    env.density[0], env.density[1] = rhoA, rhoB
    env.signal.elapsed = elapsed
    return env


def tau_star(nA, nB, cfg):
    L = cfg.yellow + cfg.all_red
    return nA * (2 * L + max(cfg.green_min - nB / cfg.saturation_rate, 0.0)) / (nA + nB)


def job(args):
    case, n_cells, lam, nA, nB, k, H = args
    cfg = TrafficConfig(n_cells=n_cells, stochastic_arrivals=False)
    if case == "G":
        rA, rB = place_platoon(cfg, nA, k), place_queue(cfg, nB)
    else:
        rA, rB = place_queue(cfg, nA), place_platoon(cfg, nB, k)
    if rA is None or rB is None:
        return None
    env = make_env(cfg, lam, rA, rB)
    full = CTMPlanner(horizon=H).q_values(env)
    queue = CTMPlanner(horizon=H, aggregate=True).q_values(env)
    return dict(case=case, n_cells=n_cells, lam_A=lam[0], lam_B=lam[1], n_A=nA, n_B=nB, tau=k,
                Q_keep=full[0], Q_switch=full[1], delta=full[1] - full[0],
                delta_queue_view=queue[1] - queue[0],
                switch_full=bool(full[1] < full[0] - 1e-9), switch_queue_view=bool(queue[1] < queue[0] - 1e-9))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--horizon", type=int, default=60)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for n_cells in (10, 40):
        for lam in ((0.0, 0.0), (0.22, 0.25)):
            for nA in (1, 2, 3, 4):
                for nB in (2, 4, 6, 8, 12, 16):
                    for k in range(0, n_cells):
                        jobs.append(("G", n_cells, lam, nA, nB, k, a.horizon))
            for nA in (0, 2):
                for nB in (2, 4, 8):
                    for k in range(0, min(n_cells, 30)):
                        jobs.append(("R", n_cells, lam, nA, nB, k, a.horizon))
    with mp.Pool(a.workers) as pool:
        rows = [r for r in pool.map(job, jobs, chunksize=4) if r is not None]
    df = pd.DataFrame(rows)
    cfg = TrafficConfig()
    G = df[df.case == "G"].copy()
    G["tau_star_theory"] = [tau_star(a_, b_, cfg) for a_, b_ in zip(G.n_A, G.n_B)]
    R_ = df[df.case == "R"].copy()
    G.to_csv(OUT / "case_G.csv", index=False)
    R_.to_csv(OUT / "case_R.csv", index=False)

    summ = {"horizon_s": a.horizon, "lost_time_s": cfg.yellow + cfg.all_red, "boundaries_G": [], "boundaries_R": []}
    for (n_cells, lA, nA, nB), g in G.groupby(["n_cells", "lam_A", "n_A", "n_B"]):
        g = g.sort_values("tau")
        sw = g[g.switch_full]
        summ["boundaries_G"].append(dict(n_cells=int(n_cells), lam_A=float(lA), n_A=int(nA), n_B=int(nB),
                                         tau_max_tested=int(g.tau.max()),
                                         tau_star_exact=int(sw.tau.min()) if len(sw) else None,
                                         keep_again_after=(int(g[(g.tau > sw.tau.min()) & ~g.switch_full].tau.min())
                                                           if len(sw) and ((g.tau > sw.tau.min()) & ~g.switch_full).any() else None),
                                         tau_star_theory=round(tau_star(nA, nB, cfg), 2),
                                         queue_view_switches=int(g.switch_queue_view.sum())))
    for (n_cells, lA, nA, nB), g in R_.groupby(["n_cells", "lam_A", "n_A", "n_B"]):
        sw = g[g.switch_full]
        summ["boundaries_R"].append(dict(n_cells=int(n_cells), lam_A=float(lA), n_A=int(nA), n_B=int(nB),
                                         switch_now_at_tau=[int(t) for t in sw.tau],
                                         queue_view_switch_fraction=round(float(g.switch_queue_view.mean()), 2)))
    flips = df.groupby(["case", "n_cells", "lam_A"]).apply(lambda g: round(float((g.switch_full != g.switch_queue_view).mean()), 3))
    summ["flip_fraction"] = {f"{c}_cells{n}_lam{l}": v for (c, n, l), v in flips.items()}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ["flip_fraction"], indent=1))
    for b in summ["boundaries_G"]:
        print("G", b)
    for b in summ["boundaries_R"]:
        print("R", b)


if __name__ == "__main__":
    main()
