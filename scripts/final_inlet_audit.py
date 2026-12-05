#!/usr/bin/env python3
"""Reproduce winning inlet schedules and audit their departure-weighted cost."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from inlet_counterfactual import density_pair, INFLOW, CLOSURE_SECONDS
from physical_chain import ROOT, arrival_curve_costs, config
from traffic_cps.arrival_rule import arrival_curve
from traffic_cps.core import CTMIntersection, SignalController
from traffic_cps.planner import _patterns, schedule_actions, simulate


def replay(cfg, age, rho, source, rate, pattern, caps, key):
    signal = SignalController(cfg)
    signal.elapsed = age
    rho, source = rho.copy(), source.copy()
    outflow = np.zeros(2)
    admitted = np.zeros(2)
    total_cost = 0.
    rows = []
    for t, action in enumerate(schedule_actions(pattern)):
        served, phase = signal.step(action)
        sending = np.minimum(cfg.free_speed * rho, cfg.capacity)
        receiving = np.minimum(cfg.wave_speed * (cfg.jam_density - rho), cfg.capacity)
        received = np.minimum(source + rate, receiving[:, 0])
        received = np.minimum(received, caps[t])
        discharged = np.minimum(sending[:, -1], cfg.saturation_rate) * (served == np.arange(2))
        mass = rho.sum(axis=1) * cfg.dx
        total_cost += float((mass + source).sum())
        for a in (0, 1):
            rows.append(dict(**key, t=t, approach=a, mode=phase.name, action=action,
                             density=" ".join(f"{v:.12g}" for v in rho[a]),
                             source=source[a], road_mass=mass[a], external_arrivals_before=t * rate[a],
                             admitted_before=admitted[a],
                             departed_before=outflow[a], f_in=received[a], f_out=discharged[a],
                             cost_through_step=total_cost))
        inner = np.minimum(sending[:, :-1], receiving[:, 1:])
        flux = np.column_stack((received, inner, discharged))
        rho += (flux[:, :-1] - flux[:, 1:]) / cfg.dx
        source += rate - received
        np.testing.assert_allclose(rho.sum(axis=1) * cfg.dx + source,
                                   mass + np.array([r["source"] for r in rows[-2:]]) + rate - discharged,
                                   atol=1e-10, rtol=0)
        assert np.min(rho) >= -1e-10 and np.max(rho) <= cfg.jam_density + 1e-10
        outflow += discharged
        admitted += received
    return total_cost, rows


def admission_curve(cfg, rho, source, rates, caps, horizon):
    curves = np.array([arrival_curve(r, 0., 0., cfg, horizon) for r in rho])
    queue = source.copy()
    for k in range(max(0, horizon - cfg.n_cells)):
        queue += rates
        inlet = np.minimum(queue, caps[k])
        queue -= inlet
        curves[:, k + cfg.n_cells] += inlet
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records, results = [], []
    cfg = config(150, 1)
    historical = ROOT / "outputs/investigation/inlet_counterfactual"
    reference = pd.concat([pd.read_csv(historical / file) for file in ("screen.csv", "refinement.csv")])
    for demand, age, horizon in (("dry", 8, 40), ("high", 24, 40),
                                  ("moderate", 24, 40), ("moderate", 24, 50)):
        a, b, q = INFLOW[demand]
        rates, source = np.array([a, b]), np.array([q, 0.])
        patterns = _patterns(age, horizon, 8, 40, 5, 1)
        switch = patterns[:, 0] < 0
        for view, rho in density_pair(cfg, 0, 2).items():
            caps = np.full((horizon, 2), cfg.capacity)
            if view == "metered":
                caps[:CLOSURE_SECONDS, 0] = 0.
            costs = simulate(rho, source, patterns, np.tile(rates, (horizon, 1)), cfg, entrance_caps=caps)
            key = dict(demand=demand, horizon=horizon, view=view)
            winner_ids = [np.flatnonzero(mask)[costs[mask].argmin()] for mask in (~switch, switch)]
            departures, audit_costs, requests = [], [], []
            for first, position in enumerate(winner_ids):
                pattern = patterns[position]
                audit_cost, trace = replay(cfg, age, rho, source, rates, pattern, caps,
                                           dict(**key, first=first))
                np.testing.assert_allclose(audit_cost, costs[position], atol=1e-9, rtol=0)
                if view != "metered":
                    env = CTMIntersection(cfg)
                    env.reset(profile="constant", demand=rates, initial_density=rho)
                    env.source_queue = source.copy()
                    env.signal.elapsed = age
                    for k, request in enumerate(schedule_actions(pattern)):
                        info = env.step(request)[-1]
                        np.testing.assert_allclose(info["departures"], [r["f_out"] for r in trace[2*k:2*k+2]],
                                                   atol=1e-10, rtol=0)
                    np.testing.assert_allclose(audit_cost, env.total_vehicle_seconds, atol=1e-9, rtol=0)
                records.extend(trace)
                requests.append(" ".join(str(i) for i, u in enumerate(schedule_actions(pattern)) if u))
                audit_costs.append(audit_cost)
                departures.append(np.array([r["departed_before"] for r in trace]).reshape(horizon, 2).sum(axis=1))
            trace_gap = float(np.sum(departures[0] - departures[1]))
            np.testing.assert_allclose(audit_costs[1] - audit_costs[0], trace_gap, atol=1e-9, rtol=0)
            saved = reference.query("demand == @demand and horizon_s == @horizon and age_s == @age "
                                    "and dx_m == 15 and view == @view and green_stopline_mass == 0 and red_mass == 2")
            assert len(saved) == 1
            np.testing.assert_allclose(audit_costs, saved[["ctm_keep", "ctm_switch"]].iloc[0],
                                       atol=1e-9, rtol=0)
            curve_gaps = []
            for limits in (np.full_like(caps, cfg.capacity), caps):
                arr = admission_curve(cfg, rho, source, rates, limits, horizon)
                reduced = arrival_curve_costs(arr, patterns, cfg.saturation_rate)
                curve_gaps.append(reduced[switch].min() - reduced[~switch].min())
            results.append(dict(**key, ctm_keep=audit_costs[0], ctm_switch=audit_costs[1], ctm_gap=trace_gap,
                                keep_requests=requests[0], switch_requests=requests[1],
                                original_curve_gap=curve_gaps[0], cap_aware_curve_gap=curve_gaps[1]))
    detail = pd.DataFrame(records)
    detail.to_csv(args.output / "inlet_trajectories.csv", index=False)
    pd.DataFrame(results).to_csv(args.output / "inlet_audit.csv", index=False)
    plot(detail, args.output)


def plot(detail, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(9, 2.6), layout="constrained")
    for ax, (demand, horizon, views, title) in zip(axes, (
        ("dry", 40, ("open", "blocked"), "(a) Dry placement"),
        ("high", 40, ("open", "metered"), "(b) High demand"),
        ("moderate", 50, ("open", "metered"), "(c) Moderate demand, 50 s"),
    )):
        chunk = detail.query("demand == @demand and horizon == @horizon")
        for view in views:
            d = chunk[chunk.view == view].groupby(["first", "t"]).departed_before.sum().unstack("first")
            ax.step(d.index, d[0] - d[1], where="post", label=view)
        ax.axhline(0, color="0.55", linewidth=.7)
        ax.set(title=title, xlabel="Time from decision [s]")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Keep minus switch departures [veh]")
    fig.savefig(out / "inlet_departures.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
