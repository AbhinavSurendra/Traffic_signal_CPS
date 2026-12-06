#!/usr/bin/env python3
"""Physical matched-state tests with exact conditional two-junction CTM costs."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from final_diagnostics import ROOT, models, scores, sha
from network_transfer import EPS, FIXED, flow_table
from physical_chain import block, config
from traffic_cps.arrival_rule import ArrivalCurveRule
from traffic_cps.network import A1, A2, B1, EXTERNAL, SINKS, Corridor, corridor_flux
from traffic_cps.planner import CTMPlanner, _patterns, schedule_actions


def prescribed(net, horizon):
    """Fixed 24 s J2 continuation starting from its actual signal clock."""
    clock = copy.copy(net.signals[1])
    served, actions = [], []
    for _ in range(horizon):
        u = FIXED.act(SimpleNamespace(signal=clock))
        green, _ = clock.step(u)
        served.append(-1 if green is None else green)
        actions.append(u)
    return np.asarray(served), actions


def batch_values(net, served, horizon):
    cfg = net.cfg
    rho = np.broadcast_to(net.density, (len(served), *net.density.shape)).copy()
    q = np.broadcast_to(net.source_queue, (len(served), 3)).copy()
    network, local = np.zeros(len(served)), np.zeros(len(served))
    for t in range(horizon):
        network += (rho.sum(axis=(1, 2)) * cfg.dx + q.sum(axis=1)) * cfg.dt
        local += (rho[:, :2].sum(axis=(1, 2)) * cfg.dx + q[:, :2].sum(axis=1)) * cfg.dt
        flux = corridor_flux(cfg, rho, q, net.rates * cfg.dt, served[:, t])
        q += cfg.dt * (net.rates - flux[:, EXTERNAL, 0])
        rho += (flux[..., :-1] - flux[..., 1:]) * (cfg.dt / cfg.dx)
    return network, local


def reference(net, horizon=40, *, joint=False, fine=None):
    cfg = net.cfg
    grid = 2 if joint else 1
    p1 = _patterns(net.signals[0].elapsed, horizon, cfg.green_min, cfg.green_max,
                   cfg.yellow + cfg.all_red, grid)
    p2, continuation = prescribed(net, horizon)
    if joint:
        # Restricted two-second duration grid, including immediate/forced switches.
        p2 = _patterns(net.signals[1].elapsed, horizon, cfg.green_min, cfg.green_max,
                       cfg.yellow + cfg.all_red, grid)
        served = np.stack((np.repeat(p1, len(p2), axis=0), np.tile(p2, (len(p1), 1))), axis=-1)
    else:
        served = np.stack((p1, np.broadcast_to(p2, p1.shape)), axis=-1)
    plant = fine if fine is not None else net
    substeps = round(1 / plant.cfg.dt)
    network, local = batch_values(plant, np.repeat(served, substeps, axis=1), horizon * substeps)
    switch = served[:, 0, 0] < 0
    winner = [np.flatnonzero(mask)[np.argmin(network[mask])] for mask in (~switch, switch)]
    values = dict(horizon=horizon, grid_s=grid, dx_m=plant.cfg.dx, dt_s=plant.cfg.dt,
                  schedules=len(served), joint=joint,
                  network_keep=network[winner[0]], network_switch=network[winner[1]],
                  local_on_network_keep=local[winner[0]], local_on_network_switch=local[winner[1]],
                  local_opt_keep=local[~switch].min(), local_opt_switch=local[switch].min())
    values["network_gap"] = values["network_switch"] - values["network_keep"]
    values["local_on_network_gap"] = values["local_on_network_switch"] - values["local_on_network_keep"]
    values["local_opt_gap"] = values["local_opt_switch"] - values["local_opt_keep"]
    return values, [served[i] for i in winner], continuation


def matched_state(a, b, tau, supply="open", scale=1):
    net = Corridor(config(150, scale))
    cfg = net.cfg
    net.signals[0].elapsed = 12 * scale
    net.density[A1] = block(cfg, 150 - 15 * tau, a / cfg.critical_density, cfg.critical_density)
    net.density[B1] = block(cfg, 150, b / cfg.jam_density, cfg.jam_density)
    if supply != "open":
        net.density[A2] = cfg.jam_density if supply == "jam" else .09
    return net


def record(net, checkpoints):
    view = net.view(0)
    before = view.observation()
    qk, qs = CTMPlanner(horizon=40).q_values(view)
    ab = ArrivalCurveRule(horizon=40).costs(view)
    result = dict(isolated_gap=qs - qk, adb_gap=float(ab[0] - ab[1:].min()),
                  features=json.dumps(before.tolist()),
                  initial_a2_supply=min(net.cfg.capacity, net.cfg.wave_speed * (net.cfg.jam_density - net.density[A2, 0])),
                  initial_network_mass=net.mass)
    for key, (kind, model, _) in checkpoints.items():
        output = scores(key, model, kind, view)
        result[f"{key}_action"] = output["action"]
        result[f"{key}_raw_gap"] = output["score_gap"]
    return result


def audit(net, values, winners, continuation, key):
    records, departures = [], []
    for first, plan in enumerate(winners):
        trial = copy.deepcopy(net)
        local_cost, rows = 0., []
        for t, (j1, j2) in enumerate(zip(schedule_actions(plan[:, 0]), continuation)):
            local_cost += trial.view(0).road_vehicle_count.sum() + trial.source_queue[:2].sum()
            forecast = trial.internal_forecast
            info = trial.step([j1, j2], trial.rates)
            np.testing.assert_array_equal(info["served"], plan[t])
            rows.append(dict(t=t, forecast=forecast, action_1=j1, action_2=j2, **info))
        name = "switch" if first else "keep"
        np.testing.assert_allclose(trial.cost, values[f"network_{name}"], atol=1e-9, rtol=0)
        np.testing.assert_allclose(local_cost, values[f"local_on_network_{name}"], atol=1e-9, rtol=0)
        frame = flow_table(rows)
        for k, v in key.items():
            frame[k] = v
        frame["first"] = name
        records.append(frame)
        departures.append(frame[["cum_sink_B1_before", "cum_sink_A2_before",
                                 "cum_sink_B2_before"]].sum(axis=1))
    identity = float((departures[0] - departures[1]).sum())
    np.testing.assert_allclose(identity, values["network_gap"], atol=1e-9, rtol=0)
    return records


def plot(flow, rows, output):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), layout="constrained")
    free = rows.query("panel == 'arrival' and horizon == 40 and not joint")
    for key, label, mark in (("theory_gap", "Two-plan theory", "o"), ("isolated_gap", "Isolated CTM", "s"),
                              ("adb_gap", "ADB", "^"), ("network_gap", "Corridor CTM", "d")):
        axes[0].plot(free.tau, free[key], marker=mark, ms=3, label=label)
    axes[0].set(title="(a) Same counts, different arrival times", xlabel="Platoon-front delay [s]",
                ylabel="Switch minus keep [vehicle-s]")
    axes[0].legend(frameon=False, fontsize=7)
    chosen = rows.query("panel == 'supply' and horizon == 40 and dx_m == 15 and not joint and example")
    axes[1].plot(chosen.initial_a2_supply, chosen.network_gap, "o-", label="Global conditional optimum")
    axes[1].plot(chosen.initial_a2_supply, chosen.local_opt_gap, "s--", label="J1 local conditional optimum")
    axes[1].set(title="(b) Same J1 observation", xlabel="Initial A2 receiving supply [veh/s]")
    axes[1].legend(frameon=False, fontsize=7)
    for supply in ("open", "jam"):
        x = flow.query("panel == 'supply' and example and supply == @supply")
        for name, style in (("keep", "-"), ("switch", "--")):
            g = x[x["first"] == name]
            axes[2].plot(g.t, g[["cum_sink_B1_before", "cum_sink_A2_before", "cum_sink_B2_before"]].sum(axis=1),
                         linestyle=style, color="#126a83" if supply == "open" else "#9d3b28",
                         label=f"{supply}, {name}")
    axes[2].set(title="(c) Corridor exit histories", xlabel="Time from decision [s]",
                ylabel="Cumulative exits [veh]")
    axes[2].legend(frameon=False, fontsize=7)
    for ax in axes[:2]:
        ax.axhline(0, color=".6", lw=.8)
    fig.savefig(output / "mechanisms.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    checkpoints = {k: v for k, v in models().items() if not k.startswith("student_counts")}
    rows, histories = [], []
    for tau in (0, 2, 3, 4, 5, 6):
        net = matched_state(2., 4., tau)
        values, winners, continuation = reference(net)
        cfg = net.cfg
        threshold = 2 * (10 + max(8 - 4 / cfg.saturation_rate, 0)) / 6
        key = dict(panel="arrival", a=2, b=4, tau=tau, supply="open", example=False)
        rows.append(dict(**key, **values, **record(net, checkpoints), theory_gap=6 * (threshold - tau)))
        records = audit(net, values, winners, continuation, key)
        assert all(not x.blocked.any() for x in records)
        histories.extend(records)
    candidates = []
    for a, b in ((2, 2), (2, 4), (4, 2), (4, 4)):
        pair, audit_pairs = [], []
        for supply in ("open", "congested", "jam"):
            net = matched_state(a, b, 0, supply)
            values, winners, continuation = reference(net)
            key = dict(panel="supply", a=a, b=b, tau=0, supply=supply, example=False)
            pair.append(dict(**key, **values, **record(net, checkpoints), theory_gap=np.nan))
            audit_pairs.append((net, values, winners, continuation, key))
        assert len({x["features"] for x in pair}) == 1
        for field in ["dqn_raw_gap", *[f"{key}_raw_gap" for key in checkpoints]]:
            if field in pair[0]:
                assert pair[0][field] == pair[1][field] == pair[2][field]
        first, last = pair[0]["network_gap"], pair[-1]["network_gap"]
        candidates.append((first * last < 0 and min(abs(first), abs(last)) > EPS,
                           abs(first - last), pair, audit_pairs))
    selected = max(range(len(candidates)), key=lambda i: candidates[i][:2])
    for i, (_, _, pair, schedule_data) in enumerate(candidates):
        for row, (net, values, winners, continuation, key) in zip(pair, schedule_data):
            key["example"] = row["example"] = i == selected
            rows.append(row)
            histories.extend(audit(net, values, winners, continuation, key))
            if i == selected and key["supply"] in ("open", "jam"):
                for horizon, joint in ((35, False), (45, False), (30, True)):
                    v, _, _ = reference(net, horizon, joint=joint)
                    rows.append(dict(**key, **v, **record(net, checkpoints), theory_gap=np.nan))
                for scale in (2, 4):
                    fine = matched_state(key["a"], key["b"], key["tau"], key["supply"], scale)
                    v, _, _ = reference(net, fine=fine)
                    rows.append(dict(**key, **v, **record(net, checkpoints), theory_gap=np.nan))
    table, flows = pd.DataFrame(rows), pd.concat(histories, ignore_index=True)
    table.to_csv(args.output / "counterfactuals.csv", index=False)
    flows.to_csv(args.output / "counterfactual_flux.csv", index=False)
    plot(flows, table, args.output)
    (args.output / "counterfactual_run.json").write_text(json.dumps(
        dict(source_sha256=sha(Path(__file__)), forecast="zero external inflow",
             reference="conditional J2 fixed 24s; joint sensitivity restricted to 2 s durations",
             chosen_a=candidates[selected][2][0]["a"], chosen_b=candidates[selected][2][0]["b"],
             primary_horizon_s=40, sensitivity_horizons_s=[35, 45, 30],
             sensitivity_cells_m=[7.5, 3.75]), indent=2) + "\n")


if __name__ == "__main__":
    main()
