#!/usr/bin/env python3
"""Bounded, paired zero-shot experiment on the two-junction corridor."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from final_diagnostics import ROOT, models, scores, sha
from traffic_cps.arrival_rule import ArrivalCurveRule
from traffic_cps.network import A1, A2, B1, B2, Corridor, ReceivingPressure
from traffic_cps.policies import FixedTime, MaxPressure

REGIMES = {"light": .08, "moderate": .16, "heavy": .23}
HORIZON = 600
TEST = tuple(range(6101, 6113))
VALID = tuple(range(6001, 6005))
OFFSETS = (0, 10, 20, 29, 39, 48)
FIXED = FixedTime(24)
PRESSURE = MaxPressure(8)
RECEIVING = ReceivingPressure(8)
ADB = ArrivalCurveRule()
NETWORKS = {}
EPS = 1e-9
LINKS = ("A1", "B1", "A2", "B2")


def frozen_action(net, name, j):
    kind, model, _ = NETWORKS[name]
    view = net.view(j)
    legal = view.signal.legal_actions()
    return scores(name, model, kind, view)["action"] if legal.all() else int(legal[1])


def actions(net, name):
    if name.startswith("fixed"):
        return [FIXED.act(net.view(j)) for j in (0, 1)]
    if name == "receiving":
        return [RECEIVING.act(net, j) for j in (0, 1)]
    if name in ("pressure", "adb"):
        policy = PRESSURE if name == "pressure" else ADB
        return [policy.act(net.view(j)) for j in (0, 1)]
    model = "dqn" if name == "dqn_window20" else name
    return [frozen_action(net, model, j) for j in (0, 1)]


def traces(net, stream, name):
    density, summary = [], []
    for t, arrivals in enumerate(stream):
        density.append(net.density.copy())
        forecast = net.internal_forecast
        choice = actions(net, name)
        info = net.step(choice, arrivals)
        summary.append(dict(t=t, forecast=forecast, action_1=choice[0], action_2=choice[1], **info))
    return np.asarray(density), summary


def flow_table(rows):
    records = []
    cum_transfer, cum_sinks = 0., np.zeros(3)
    for row in rows:
        f = row["flux"]
        record = {key: row[key] for key in ("t", "mass", "forecast", "receiving", "send", "blocked",
                                           "action_1", "action_2", "residual")}
        record.update(green_1=row["served"][0], green_2=row["served"][1],
                      phase_1=row["phases"][0], phase_2=row["phases"][1],
                      transfer=f[A1, -1], arriving_a2_last=f[A2, -2],
                      cum_transfer_before=cum_transfer)
        for i, link in enumerate(LINKS):
            record[f"in_{link}"], record[f"out_{link}"] = f[i, 0], f[i, -1]
            record[f"mass_{link}"] = row["road_mass"][i]
        for i, link in enumerate(("A1", "B1", "B2")):
            record[f"queue_{link}"] = row["source"][i]
            record[f"arrival_{link}"] = row["arrivals"][i]
        for i, link in enumerate(("B1", "A2", "B2")):
            record[f"cum_sink_{link}_before"] = cum_sinks[i]
        cum_transfer += f[A1, -1]
        cum_sinks += row["sink"]
        records.append(record)
    return pd.DataFrame(records)


def plot_trace(density, table, label, path):
    fig, axes = plt.subplots(4, 1, figsize=(8, 7), sharex=True, layout="constrained",
                             gridspec_kw={"height_ratios": [1, 1, .55, .8]})
    for ax, link in zip(axes, (A1, A2)):
        im = ax.imshow(density[:, link].T, extent=(0, len(density), 0, 150), origin="lower",
                       aspect="auto", vmin=0, vmax=.15, cmap="magma", interpolation="nearest")
        ax.set_ylabel(f"{LINKS[link]} [m]")
    fig.colorbar(im, ax=list(axes[:2]), label="Density [veh/m]", pad=.015)
    for j, color in ((1, "#117377"), (2, "#b64a23")):
        active = table[f"green_{j}"].eq(0)
        axes[2].fill_between(table.t, j - .32, j + .32, where=active, step="post", color=color)
    axes[2].set(yticks=[1, 2], yticklabels=["J1", "J2"], ylim=(.5, 2.5), ylabel="Main green")
    axes[3].step(table.t, table.transfer, where="post", label="J1 to A2")
    axes[3].step(table.t, table.out_A2, where="post", label="J2 mainline exit", alpha=.8)
    axes[3].plot(table.t, table.receiving, "--", label="A2 entrance supply", lw=.9, color=".35")
    axes[3].set(xlabel="Time [s]", ylabel="Flow [veh/s]")
    axes[3].legend(frameon=False, ncol=3, fontsize=8)
    axes[0].set_title(label)
    fig.savefig(path)
    plt.close(fig)


def benchmarks(output):
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for name in ("free_platoon", "spillback"):
        net = Corridor()
        net.density[A1, -1] = 2 / net.cfg.dx
        if name == "spillback":
            net.density[A2] = net.cfg.jam_density
        start = net.mass
        density, history = traces(net, np.zeros((100, 3)), "fixed_zero")
        table = flow_table(history)
        transfer = int(table.loc[table.transfer > EPS, "t"].iloc[0])
        exit_time = int(table.loc[table.out_A2 > EPS, "t"].iloc[0])
        if name == "free_platoon":
            assert transfer == 0 and exit_time == 10
            np.testing.assert_allclose(table.out_A2.iloc[10:14], table.transfer.iloc[:4], atol=1e-12)
        else:
            assert transfer > 0 and table.blocked.iloc[0]
            assert np.allclose(table.transfer.iloc[:transfer], 0.)
            assert table.receiving.iloc[transfer] > 0 and exit_time == 0
        np.testing.assert_allclose(net.mass + table[["out_B1", "out_A2", "out_B2"]].sum().sum(),
                                   start, rtol=0, atol=1e-10)
        table.to_csv(output / f"{name}_flux.csv", index=False)
        pd.DataFrame(density.reshape(len(density), -1),
                     columns=[f"{link}_{cell}" for link in LINKS for cell in range(net.cfg.n_cells)]
                     ).to_csv(output / f"{name}_density.csv", index_label="t")
        plot_trace(density, table, name.replace("_", " ").capitalize(), output / f"{name}.pdf")
        results[name] = dict(first_transfer=transfer, first_main_exit=exit_time,
                             blocked_steps=int(table.blocked.sum()),
                             mass_residual=float(table.residual.abs().max()))
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


def generated(regime, seed):
    rng = np.random.default_rng([seed, list(REGIMES).index(regime), 20261206])
    return rng.poisson(REGIMES[regime], size=(HORIZON, 3)).astype(float)


def relative_delay(admit, depart):
    """Pre-step per-link excess versus its own admitted mass shifted by 10 s."""
    offered = np.r_[0., np.cumsum(admit)[:-1]]
    free = np.r_[np.zeros(10), offered[:-10]]
    exited = np.r_[0., np.cumsum(depart)[:-1]]
    return float(np.maximum(free - exited, 0.).sum())


def episode(job):
    regime, seed, name, offset = job
    stream = generated(regime, seed)
    net = Corridor(rates=(REGIMES[regime],) * 3, offset=offset,
                   window=20 if name.endswith("_window20") else 10)
    density, history = traces(net, stream, name)
    table = flow_table(history)
    np.testing.assert_array_equal(table[["arrival_A1", "arrival_B1", "arrival_B2"]], stream)
    arrivals = stream.sum()
    exits = table[["out_B1", "out_A2", "out_B2"]].sum().sum()
    np.testing.assert_allclose(net.mass, arrivals - exits, atol=1e-8, rtol=0)
    # Crossings into the last cell become eligible on the next update.
    arrivals_last = np.r_[0., table.arriving_a2_last.to_numpy()[:-1]]
    next_green = table.green_2.eq(0).to_numpy()
    ready_overlap = float(arrivals_last[next_green].sum() / arrivals_last.sum()) if arrivals_last.sum() else np.nan
    projected = np.r_[np.zeros(10), table.transfer.to_numpy()[:-10]]
    projected_overlap = float(projected[next_green].sum() / projected.sum()) if projected.sum() else np.nan
    spill = table.receiving.to_numpy() <= .05
    record = dict(regime=regime, seed=seed, policy=name, offset_s=offset,
                  stream_sha256=hashlib.sha256(stream.tobytes()).hexdigest(),
                  arrivals=arrivals, exits=exits, residual_occupancy=net.mass, vehicle_time=net.cost,
                  time_per_arrival=net.cost / arrivals, internal_crossings=table.transfer.sum(),
                  blocked_green_s=int(table.blocked.sum()), spill_s=int(spill.sum()),
                  spill_events=int((spill & ~np.r_[False, spill[:-1]]).sum()),
                  ready_overlap=ready_overlap, free_arrival_overlap=projected_overlap,
                  main_green_j1=table.green_1.eq(0).mean(), main_green_j2=next_green.mean(),
                  ready_minus_green_share=ready_overlap - next_green.mean(),
                  free_arrival_minus_green_share=projected_overlap - next_green.mean(),
                  max_residual=table.residual.abs().max(),
                  clearance_j1=table.green_1.lt(0).mean(), clearance_j2=table.green_2.lt(0).mean(),
                  switches_j1=table.action_1.sum(), switches_j2=table.action_2.sum(),
                  mean_external_queue=table[["queue_A1", "queue_B1", "queue_B2"]].sum(axis=1).mean(),
                  end_external_queue=net.source_queue.sum(),
                  peak_external_queue=table[["queue_A1", "queue_B1", "queue_B2"]].max().max(),
                  causal_rate_min=table.forecast.min(), causal_rate_max=table.forecast.max(),
                  causal_rate_p05=table.forecast.quantile(.05), causal_rate_p95=table.forecast.quantile(.95))
    for i, link in enumerate(LINKS):
        record[f"delay_{link}"] = relative_delay(table[f"in_{link}"], table[f"out_{link}"])
        record[f"mean_congested_excess_{link}"] = np.maximum(density[:, i] - net.cfg.critical_density, 0.).sum(axis=1).mean() * net.cfg.dx
        record[f"max_density_{link}"] = density[:, i].max()
    for link in ("B1", "A2", "B2"):
        record[f"departures_{link}"] = table[f"out_{link}"].sum()
    return record


def differences(table):
    rng = np.random.default_rng(20261206)
    records = []
    for regime, group in table.groupby("regime"):
        for reference in ("fixed_offset", "pressure", "receiving"):
            for metric in ("vehicle_time", "exits", "blocked_green_s", "ready_overlap",
                           "ready_minus_green_share", "delay_A2"):
                values = group.pivot(index="seed", columns="policy", values=metric)
                for policy in values:
                    if policy == reference:
                        continue
                    d = (values[policy] - values[reference]).dropna().to_numpy()
                    if len(d) == 0:
                        continue
                    samples = d[rng.integers(len(d), size=(4000, len(d)))].mean(axis=1)
                    lo, hi = np.quantile(samples, [.025, .975])
                    records.append(dict(regime=regime, policy=policy, baseline=reference, metric=metric,
                                        n=len(d), mean=d.mean(), low=lo, high=hi))
    return pd.DataFrame(records)


def plot_paired(table, diffs, path):
    labels = list(table.policy.unique())
    fig, axes = plt.subplots(1, 3, figsize=(10, 5), sharey=True, layout="constrained")
    for ax, regime in zip(axes, REGIMES):
        group = diffs.query("regime == @regime and baseline == 'fixed_offset' and metric == 'vehicle_time'").set_index("policy")
        for i, p in enumerate(labels):
            if p in group.index:
                r = group.loc[p]
                ax.errorbar(r["mean"], i, xerr=[[r["mean"] - r.low], [r.high - r["mean"]]],
                            fmt="o", color="#087582" if p.startswith("rate_free") else "#333333", ms=4)
        ax.axvline(0, color=".55", lw=.8)
        ax.set(title=regime.capitalize(), xlabel="Paired difference [vehicle-s]")
    axes[0].set(yticks=np.arange(len(labels)), yticklabels=labels, ylim=(len(labels) - .5, -.5))
    fig.savefig(path)
    plt.close(fig)


def study(output, workers):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    NETWORKS.update({k: v for k, v in models().items() if v[0] != "student_counts"})
    manifest = json.loads((ROOT / "outputs/investigation/final_diagnostics/run.json").read_text())
    for name, (_, _, path) in NETWORKS.items():
        assert sha(path) == manifest["checkpoints"][name]["sha256"], name
    expected = set(manifest["checkpoints"]) - {k for k in manifest["checkpoints"] if k.startswith("student_counts")}
    policy_names = ["fixed_zero", "fixed_offset", "pressure", "adb", "receiving", *NETWORKS,
                    "dqn_window20"]
    with mp.Pool(workers) as pool:
        tuning = pd.DataFrame(pool.map(episode, [(regime, seed, "fixed_offset", offset)
                                               for regime in REGIMES for seed in VALID for offset in OFFSETS]))
        selected = tuning.groupby(["regime", "offset_s"]).vehicle_time.mean().groupby(level=0).idxmin()
        offsets = {regime: int(key[1]) for regime, key in selected.items()}
        tuning.to_csv(output / "offset_validation.csv", index=False)
        jobs = [(regime, seed, name, offsets[regime] if name == "fixed_offset" else 0)
                for regime in REGIMES for seed in TEST for name in policy_names]
        table = pd.DataFrame(pool.map(episode, jobs))
    assert table.groupby(["regime", "seed"]).stream_sha256.nunique().eq(1).all()
    table.to_csv(output / "episodes.csv", index=False)
    table.groupby(["regime", "policy"]).mean(numeric_only=True).to_csv(output / "means.csv")
    paired = differences(table)
    paired.to_csv(output / "paired.csv", index=False)
    plot_paired(table, paired, output / "paired_vehicle_time.pdf")
    for name in ("fixed_offset", "rate_free_513", "adb", "receiving"):
        if name not in policy_names:
            continue
        net = Corridor(rates=(REGIMES["heavy"],) * 3, offset=offsets["heavy"] if name == "fixed_offset" else 0)
        dens, history = traces(net, generated("heavy", TEST[0]), name)
        flow = flow_table(history)
        flow.to_csv(output / f"heavy_{name}_trace.csv", index=False)
        plot_trace(dens, flow, f"Heavy demand, seed {TEST[0]}, {name}", output / f"heavy_{name}.pdf")
    settings = dict(regimes=REGIMES, horizon=HORIZON, test_seeds=TEST, validation_seeds=VALID,
                    candidates=OFFSETS, offsets=offsets, pressure_margin=8., reference_green=24,
                    adapter_window=10, sensitivity_window=20, spill_supply_veh_s=.05,
                    checkpoint_source="isolated final diagnostics", missing=sorted(expected - set(NETWORKS)),
                    checkpoints={name: dict(kind=kind, path=str(path.relative_to(ROOT)), sha256=sha(path))
                                 for name, (kind, _, path) in NETWORKS.items()},
                    source_sha256={f: sha(ROOT / f) for f in
                                  ("traffic_cps/network.py", "traffic_cps/core.py",
                                   "traffic_cps/arrival_rule.py", "scripts/network_transfer.py")},
                    numpy=np.__version__, torch=str(torch.__version__))
    (output / "run.json").write_text(json.dumps(settings, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("benchmarks", "study"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.part == "benchmarks":
        benchmarks(args.output)
    else:
        study(args.output, args.workers)


if __name__ == "__main__":
    main()
