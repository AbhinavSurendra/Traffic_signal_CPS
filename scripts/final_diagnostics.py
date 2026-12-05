#!/usr/bin/env python3
"""Prespecified switching landscapes and independent frozen-policy returns."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import torch

from physical_chain import (ROOT, AGE, HORIZON, GAMMA, EPS, block,
                            arrival_curve_costs, config)
from distill_planner import Student, features
from traffic_cps.arrival_rule import ArrivalCurveRule
from traffic_cps.bellman import BellmanSwitch, ReducedConfig
from traffic_cps.core import CTMIntersection, TrafficConfig
from traffic_cps.planner import _patterns, schedule_actions, simulate
from traffic_cps.rl import load_dqn


CHECKPOINTS = ROOT / "outputs/investigation"
SEEDS = (513, 514, 515)
VISIT_SEEDS = (5101, 5102, 5103, 5104)
MC_HORIZONS = (40, 180)
MC_TRIALS = 160
NEAR_TIE = 1.0  # vehicle-seconds, CTM reference
RNG_SEED = 20261204


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def models():
    result = {}
    root = ROOT / "outputs/final/dqn.pt"
    result["dqn"] = ("reward", load_dqn(root), root)
    for seed in SEEDS:
        path = CHECKPOINTS / f"seed_study/ckpt/no_rate_obs_s{seed}.pt"
        if path.is_file():
            result[f"rate_free_{seed}"] = ("rate_free", load_dqn(path), path)
        for view in ("full", "counts"):
            path = CHECKPOINTS / f"distill/ckpt/{view}_s{seed}.pt"
            if path.is_file():
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                result[f"student_{view}_{seed}"] = (
                    f"student_{view}", Student(checkpoint["state_dict"], view), path)
    return result


def platoon(a, b, tau, age):
    cfg = config(150, 1)
    density = np.array([block(cfg, 150 - 15 * tau, a / cfg.critical_density, cfg.critical_density),
                        block(cfg, 150, b / cfg.jam_density, cfg.jam_density)])
    np.testing.assert_allclose(density.sum(axis=1) * cfg.dx, [a, b], rtol=0, atol=1e-10)
    env = CTMIntersection(cfg)
    env.reset(profile="constant", demand=[0., 0.], initial_density=density)
    env.signal.elapsed = age
    return env


def gap(cost, mask):
    return float(cost[mask].min() - cost[~mask].min())


def theory_gap(env, a, b, tau):
    """Continuous two-plan delay balance and the same plans on the discrete CTM."""
    cfg = env.cfg
    mu, lost = cfg.saturation_rate, cfg.yellow + cfg.all_red
    red_service = max(cfg.green_min, b / mu)
    crossover = a * (2 * lost + red_service - b / mu) / (a + b)
    keep_delay = b * (tau + a / mu)
    switch_delay = a * max(0., 2 * lost + red_service - tau)
    # The reference pair has no demand after the initial state, and serves all
    # vehicles. Round service times up for the one-second signal clock.
    keep_end = tau + int(np.ceil(a / mu))
    red_end = max(cfg.green_min, int(np.ceil(b / mu)))
    keep = np.full((1, HORIZON), 1)
    keep[:, :keep_end] = 0
    keep[:, keep_end:keep_end + lost] = -1
    switch = np.zeros((1, HORIZON), dtype=int)
    switch[:, :lost] = -1
    switch[:, lost:lost + red_end] = 1
    switch[:, lost + red_end:2 * lost + red_end] = -1
    served = np.concatenate((keep, switch))
    # The late schedule tail is empty; check all actuations and completion.
    audited_costs = []
    for pattern in served:
        trial = env.clone()
        for action in schedule_actions(pattern):
            trial.step(action)
        assert trial.total_vehicle_count < 1e-8
        audited_costs.append(trial.total_vehicle_seconds)
    exact = simulate(env.density, env.source_queue, served, np.zeros((HORIZON, 2)), cfg)
    np.testing.assert_allclose(exact, audited_costs, atol=1e-9, rtol=0)
    return crossover, switch_delay - keep_delay, float(exact[1] - exact[0])


def scores(name, model, kind, env):
    if kind.startswith("student"):
        obs = features(env, model.kind)
    else:
        obs = env.observation()
        if kind == "rate_free":
            obs[2 * env.cfg.n_cells + 2:2 * env.cfg.n_cells + 4] = 0
    with torch.no_grad():
        values = model.net(torch.as_tensor(obs, dtype=torch.float32)).numpy()
    raw = float(values[1] - values[0])
    return dict(model=name, kind=kind, action=int(raw > 0), score_gap=raw,
                net_cost_gap=-50 * raw if not kind.startswith("student") else np.nan)


def compare(env, label, name, networks, meta, reduced, predictions):
    cfg = env.cfg
    rates = env.demand_rate()
    age = env.signal.elapsed
    green = env.signal.green_approach
    assert env.signal.legal_actions().all()
    relative = _patterns(age, HORIZON, cfg.green_min, cfg.green_max, cfg.yellow + cfg.all_red, 1)
    served = np.where(relative < 0, -1, np.where(relative == 0, green, 1 - green))
    switch = relative[:, 0] < 0
    inflow = np.tile(rates, (HORIZON, 1))
    ctm = simulate(env.density, env.source_queue, served, inflow, cfg)
    discounted = simulate(env.density, env.source_queue, served, inflow, cfg,
                          discount_per_second=GAMMA)
    rule = ArrivalCurveRule(horizon=HORIZON)
    adb = rule.costs(env)
    point = arrival_curve_costs(rule.curves(env), relative, cfg.saturation_rate)
    key = (float(rates[green]), float(rates[1 - green]))
    if key not in reduced:
        reduced[key] = BellmanSwitch(ReducedConfig(lam_a=key[0], lam_b=key[1], dt=1.,
                                                   green_min=8, green_max=40, clearance=5),
                                       horizon=HORIZON)
    counts = (env.road_vehicle_count + env.source_queue)[[green, 1 - green]]
    row = dict(panel=label, state=name, age=age, green_approach=green, time=env.t,
               profile=env.profile, rate_a=rates[0], rate_b=rates[1],
               base_rate_a=env.base_demand[0], base_rate_b=env.base_demand[1],
               queue_a=env.source_queue[0], queue_b=env.source_queue[1],
               rho_a=json.dumps(env.density[0].tolist()), rho_b=json.dumps(env.density[1].tolist()),
               **meta, ctm_keep=float(ctm[~switch].min()), ctm_switch=float(ctm[switch].min()),
               ctm_gap=gap(ctm, switch), discounted_ctm_gap=gap(discounted, switch),
               count_gap=reduced[key].delta(*counts, age=age), adb_gap=float(adb[0] - adb[1:].min()),
               arrival_gap=gap(point, switch))
    preds = [dict(panel=label, state=name, **scores(key, model, kind, env))
             for key, (kind, model, _) in networks.items()]
    predictions.extend(preds)
    row["dqn_action"] = preds[0]["action"]
    row["dqn_gap"] = preds[0]["net_cost_gap"]
    return row


def visit_states(policy):
    for profile in ("variable", "wave"):
        for seed in VISIT_SEEDS:
            env = CTMIntersection(TrafficConfig())
            env.reset(seed=seed, profile=profile)
            times = iter((40, 100, 160, 220))
            threshold = next(times)
            while env.t < 300 and threshold is not None:
                if env.t >= threshold and env.signal.legal_actions().all():
                    history = env.signal_history
                    env.signal_history = []
                    sample = env.clone()
                    env.signal_history = history
                    yield f"{profile}_{seed}_{env.t}", seed, sample
                    threshold = next(times, None)
                env.step(policy.act(env))


def action(gap_value):
    return int(gap_value < -EPS)


def stratify(rows, limit):
    buckets = {}
    for row in rows:
        key = action(row["ctm_gap"]), row["dqn_action"]
        buckets.setdefault(key, []).append(row)
    selected = []
    for group in buckets.values():
        by_margin = sorted(group, key=lambda r: (abs(r["ctm_gap"]), r["state"]))
        ranks = np.linspace(0, len(group) - 1, min(limit, len(group)), dtype=int)
        selected.extend(by_margin[i] for i in ranks)
    return selected


def trajectory(initial, first, policy, seed=None, deterministic=False):
    env = initial.clone()
    env.cfg = replace(env.cfg, stochastic_arrivals=not deterministic,
                      horizon=env.t + MC_HORIZONS[-1])
    env.signal.config = env.cfg
    if deterministic:
        rate = env.demand_rate()
        env.profile, env.base_demand = "constant", rate
    else:
        env.rng = np.random.default_rng(seed)
    costs, realized = [], []
    for k in range(HORIZON if deterministic else MC_HORIZONS[-1]):
        _, reward, _, info = env.step(first if k == 0 else policy.act(env))
        costs.append(-50 * reward * GAMMA ** k)
        realized.append(info["arrivals"])
    return np.cumsum(costs), np.asarray(realized)


def paired_trial(env, policy, seed=None, deterministic=False):
    keep, arrivals_k = trajectory(env, 0, policy, seed, deterministic)
    switch, arrivals_s = trajectory(env, 1, policy, seed, deterministic)
    np.testing.assert_array_equal(arrivals_k, arrivals_s)
    return keep, switch


def monte_carlo(job):
    row, env, reference, samples = job
    policy = load_dqn(reference, env.cfg)
    torch.set_num_threads(1)
    pairs = []
    # Identical seeds in both arms; the seed list is frozen across selected states.
    no_demand = env.profile == "constant" and not np.any(env.base_demand)
    for trial in range(1 if no_demand else samples):
        seed = RNG_SEED + 1 + trial
        keep, switch = paired_trial(env, policy, seed)
        pairs.extend(dict(state=row["state"], seed=seed, horizon=h,
                          keep=keep[h - 1], switch=switch[h - 1],
                          gap=switch[h - 1] - keep[h - 1]) for h in MC_HORIZONS)
    keep, switch = paired_trial(env, policy, deterministic=True)
    assert keep[-1] >= row["discounted_keep"] - 1e-7
    assert switch[-1] >= row["discounted_switch"] - 1e-7
    return pairs, dict(state=row["state"], ctm_keep=row["discounted_keep"],
                       ctm_switch=row["discounted_switch"], dqn_keep=keep[-1],
                       dqn_switch=switch[-1], dqn_gap=switch[-1] - keep[-1])


def metrics(frame, method, predicted):
    truth = frame.ctm_gap < -EPS
    predicted = np.asarray(predicted, dtype=bool)
    correct = predicted == truth
    by_class = [correct[truth == choice].mean() for choice in (False, True)
                if (truth == choice).any()]
    conditional = (frame.count_gap < -EPS) != truth
    decisive = frame.ctm_gap.abs() > NEAR_TIE + EPS
    return dict(method=method, n=len(frame), agreement=correct.mean(),
                balanced_accuracy=np.mean(by_class) if len(by_class) == 2 else None,
                keep_recall=float(correct[~truth].mean()) if (~truth).any() else None,
                switch_recall=float(correct[truth].mean()) if truth.any() else None,
                switch_rate=predicted.mean(), count_disagree_n=int(conditional.sum()),
                count_disagree_agreement=correct[conditional].mean() if conditional.any() else None,
                decisive_n=int(decisive.sum()),
                decisive_agreement=correct[decisive].mean() if decisive.any() else None,
                mean_regret=np.where(correct, 0., frame.ctm_gap.abs()).mean())


def summaries(frame, predictions, pairs, output):
    scores_rows, boundaries = [], []
    for panel, chunk in frame.groupby("panel"):
        for key in ("theory", "count", "adb", "arrival", "discounted_ctm"):
            column = f"{key}_gap"
            subset = chunk.dropna(subset=[column])
            if len(subset):
                scores_rows.append(dict(panel=panel, **metrics(subset, key, subset[column] < -EPS)))
        for name, pred in predictions[predictions.panel == panel].groupby("model"):
            join = chunk.merge(pred[["state", "action"]], on="state", validate="one_to_one")
            scores_rows.append(dict(panel=panel, **metrics(join, name, join.action)))
    for key, group in frame.dropna(subset=["tau"]).groupby(["panel", "age", "a", "b"]):
        group = group.sort_values("tau")
        cross = group.threshold.iloc[0]
        ct = group.loc[group.ctm_gap < -EPS, "tau"]
        boundaries.append(dict(zip(("panel", "age", "a", "b"), key),
                               first_ctm_switch=ct.min(), theory_tau=cross,
                               first_predicted_integer=int(np.floor(cross + EPS)) + 1,
                               maximum_tau=group.tau.max(),
                               ctm_has_both_actions=len(ct) > 0 and len(ct) < len(group)))
    pd.DataFrame(scores_rows).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(boundaries).to_csv(output / "boundaries.csv", index=False)
    grouped = []
    rng = np.random.default_rng(RNG_SEED)
    for (state, horizon), sample in pairs.groupby(["state", "horizon"]):
        values = sample.gap.to_numpy()
        intervals = values[rng.integers(0, len(values), (4000, len(values)))].mean(axis=1)
        lo, hi = np.quantile(intervals, [.025, .975])
        grouped.append(dict(state=state, horizon=horizon, n=len(values), mean=values.mean(),
                            low=lo, high=hi, resolved=bool(lo > NEAR_TIE or hi < -NEAR_TIE)))
    result = pd.DataFrame(grouped).merge(frame[["state", "panel", "ctm_gap", "discounted_ctm_gap",
                                               "dqn_gap", "dqn_action"]], on="state")
    result["net_minus_return"] = result.dqn_gap - result["mean"]
    return result


def plot(frame, values, predictions, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm

    fig, axes = plt.subplot_mosaic([["theory", "ctm", "dqn"], ["slice", "slice", "mc"],
                                   ["actions", "actions", "mc"]],
                                  gridspec_kw={"height_ratios": [1., .87, .24]},
                                  figsize=(9.3, 6.3), layout="constrained")
    panel = frame[frame.panel == "independent"]
    bound = max(50, 50 * int(np.ceil(panel[["ctm_gap", "theory_gap", "dqn_gap"]].abs().max().max() / 50)))
    color_scale = SymLogNorm(linthresh=5, vmin=-bound, vmax=bound)
    color = None
    for key, title in (("theory", "(a) Two-plan theory"), ("ctm", "(b) Full CTM"),
                       ("dqn", "(c) Reward-trained DQN")):
        ax = axes[key]
        table = panel.pivot(index="b", columns="tau", values=f"{key}_gap")
        color = ax.pcolormesh(table.columns, table.index, table.values, cmap="RdBu_r",
                              norm=color_scale, shading="nearest")
        if table.values.min() < -EPS and table.values.max() > EPS:
            ax.contour(table.columns, table.index, table.values, [0], colors="black", linewidths=1)
        ax.set(title=title, xlabel=r"Platoon arrival delay $\tau$ [s]")
    axes["theory"].set_ylabel("Opposing queue [vehicles]")
    fig.colorbar(color, ax=[axes[k] for k in ("theory", "ctm", "dqn")],
                 label=r"Cost-sign gap [veh-s]", ticks=[-bound, -30, -5, 0, 5, 30, bound],
                 format="%g")
    ax = axes["slice"]
    slice_data = panel[panel.b == 4].sort_values("tau")
    for key, label, mark in (("theory_gap", "Two-plan theory", "o"), ("ctm_gap", "Full CTM", "s"),
                              ("arrival_gap", "Arrival-curve Bellman", "^"),
                              ("count_gap", "Count Bellman", "d")):
        ax.plot(slice_data.tau, slice_data[key], marker=mark, label=label, ms=3)
    ax.axhline(0, color="0.6", linewidth=.8)
    ax.set(title="(d) Matched slice, red queue = 4", ylabel="Physical gap [veh-s]")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    actions = axes["actions"]
    actions.sharex(ax)
    ax.tick_params(labelbottom=False)
    for lane, name, mark in ((2, "dqn", "o"), (1, "student_full_513", "s"),
                             (0, "student_counts_513", "^")):
        pred = predictions[predictions.model == name]
        joined = slice_data.merge(pred[["state", "action"]], on="state")
        for choice, group in joined.groupby("action"):
            actions.scatter(group.tau, np.full(len(group), lane), marker=mark,
                            facecolors="black" if choice else "white", edgecolors="black", s=21)
    actions.set(yticks=[0, 1, 2], yticklabels=["Hidden student", "Full student", "DQN"],
                xlabel="Platoon arrival delay [s]", ylim=(-.5, 2.5))
    actions.tick_params(axis="y", labelsize=7, length=0)
    actions.spines[["top", "left", "right"]].set_visible(False)
    ax = axes["mc"]
    for label, group in values[values.horizon == MC_HORIZONS[-1]].groupby("panel"):
        ax.errorbar(group.dqn_gap, group["mean"], yerr=[group["mean"] - group.low,
                     group.high - group["mean"]], fmt="o", capsize=2, ms=4, label=label)
    low, high = min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([low, high], [low, high], ":", color="0.5")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_yscale("symlog", linthresh=10)
    ax.set(title="(e) Frozen-policy return", xlabel="DQN gap [veh-s]", ylabel="Paired MC gap [veh-s]")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(output / "landscape.pdf")
    fig.savefig(output / "landscape.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archived", type=Path, required=True, help="Saved Section 9 action_values.csv")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    networks = models()
    reduced, rows, predictions, envs = {}, [], [], {}
    archived = pd.read_csv(args.archived).query("case == 'platoon' and dx_m == 15")
    old = pd.read_csv(CHECKPOINTS / "platoon_rule/case_G.csv")
    # Only in-range legacy cases at the reference geometry. Re-evaluate them
    # over the new 40 s horizon; their H=60 values stay in a distinct column.
    legacy_panel = old.query("n_cells == 10 and lam_A == 0 and n_A == 4 and n_B in [4, 8]")
    for panel, age, cases in (
        ("archived", AGE, [(r.green_veh, r.red_veh, int(r.offset_cells_at_base), r.ctm_delta_veh_s)
                           for r in archived.itertuples()]),
        ("legacy", AGE, [(r.n_A, r.n_B, int(r.tau), r.delta) for r in legacy_panel.itertuples()]),
        ("independent", 12, [(2, b, tau, np.nan) for b in (2, 3, 4, 5, 6, 8, 10) for tau in range(7)]),
    ):
        for a, b, tau, saved in cases:
            name = f"{panel}_{a:g}_{b:g}_{tau}"
            env = platoon(a, b, tau, age)
            threshold, theory, paired = theory_gap(env, a, b, tau)
            row = compare(env, panel, name, networks, dict(a=a, b=b, tau=tau, threshold=threshold,
                          theory_gap=theory, paired_ctm_gap=paired, saved_gap=saved, visit_seed=np.nan),
                          reduced, predictions)
            if panel == "archived":
                np.testing.assert_allclose(row["ctm_gap"], saved, atol=1e-7, rtol=0)
            rows.append(row)
            envs[name] = env
    visited = []
    for name, seed, env in visit_states(networks["dqn"][1]):
        row = compare(env, "visited", name, networks, dict(visit_seed=seed), reduced, predictions)
        visited.append(row)
        envs[name] = env
    retained = stratify(visited, 6)
    keep = {row["state"] for row in retained}
    rows.extend(visited)
    frame = pd.DataFrame(rows)
    frame["visited_stratum_selected"] = frame.state.isin(keep)
    frame.to_csv(args.output / "landscape.csv", index=False)
    pred = pd.DataFrame(predictions)
    pred.to_csv(args.output / "policy_actions.csv", index=False)
    targets = stratify([r for r in rows if r["panel"] == "independent"], 2) + stratify(retained, 2)
    jobs = []
    for target in targets:
        env = envs[target["state"]]
        served = _patterns(env.signal.elapsed, HORIZON, 8, 40, 5, 1)
        switch = served[:, 0] < 0
        green = env.signal.green_approach
        served = np.where(served < 0, -1, np.where(served == 0, green, 1 - green))
        c = simulate(env.density, env.source_queue, served, np.tile(env.demand_rate(), (HORIZON, 1)),
                     env.cfg, discount_per_second=GAMMA)
        target.update(discounted_keep=float(c[~switch].min()), discounted_switch=float(c[switch].min()))
        jobs.append((target, env, networks["dqn"][2], MC_TRIALS))
    with mp.Pool(args.workers) as pool:
        results = pool.map(monte_carlo, jobs)
    pairs = pd.DataFrame([row for table, _ in results for row in table])
    pairs.to_csv(args.output / "paired_returns.csv", index=False)
    pd.DataFrame([value for _, value in results]).to_csv(args.output / "deterministic_continuation.csv", index=False)
    values = summaries(frame[frame.panel.ne("visited") | frame.visited_stratum_selected],
                       pred[pred.state.isin(frame.loc[frame.panel.ne("visited") |
                                                       frame.visited_stratum_selected, "state"])],
                       pairs, args.output)
    values.to_csv(args.output / "value_gaps.csv", index=False)
    plot(frame, values, pred, args.output)
    metadata = dict(horizon=HORIZON, gamma=GAMMA, near_tie_veh_s=NEAR_TIE, mc_horizons=MC_HORIZONS,
                    trials=MC_TRIALS, mc_seed_base=RNG_SEED + 1, bootstrap_draws=4000,
                    visit_seeds=VISIT_SEEDS, source_hash=sha(Path(__file__)),
                    pinned=sha(args.archived),
                    source_sha256={file: sha(ROOT / file) for file in
                                   ("traffic_cps/core.py", "traffic_cps/planner.py",
                                    "traffic_cps/rl.py", "traffic_cps/arrival_rule.py",
                                    "traffic_cps/bellman.py")},
                    checkpoints={n: dict(path=str(p.relative_to(ROOT)), kind=k, sha256=sha(p))
                                 for n, (k, _, p) in networks.items()},
                    numpy=np.__version__, torch=str(torch.__version__))
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
