"""Remote verification and phase-boundary audit for the dry corridor."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from scripts.network_theory_study import block, plans, run_case, summarize
from traffic_cps.core import TrafficConfig
from traffic_cps.network import A1, B1, Corridor
from traffic_cps.network_theory import fixed_green_windows
from traffic_cps.policies import FixedTime
from traffic_cps.planner import schedule_actions
from traffic_cps.rl import load_dqn

ROOT = Path(__file__).resolve().parents[1]
HORIZON = 40
TAUS = tuple(range(7))
CLOSING = tuple(range(7, 16))
REOPENING = tuple(range(41, 50))
EPS = 1e-9
FIXED = FixedTime(24)
REPLAY_CASES = tuple((3, offset) for offset in (10, 11, 12, 44, 45, 46)) + ((2, 11),)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initial(tau, offset):
    env = Corridor(TrafficConfig(stochastic_arrivals=False), offset=offset)
    env.signals[0].elapsed = 12
    env.density[A1] = block(env.cfg, 150 - 15 * tau, 2, env.cfg.critical_density)
    env.density[B1] = block(env.cfg, 150, 4, env.cfg.jam_density)
    np.testing.assert_allclose(env.density.sum(axis=1) * env.cfg.dx, [2, 4, 0, 0])
    return env


def verify_pilot(reproduced):
    pilot = pd.read_csv(ROOT / "outputs/investigation/network_theory/pilot_gaps.csv")
    actual = pd.read_csv(reproduced / "cases.csv")
    keys = ["a", "b", "tau", "downstream_age", "horizon", "grid_s"]
    for key in keys:
        np.testing.assert_array_equal(actual[key], pilot[key])
    # The pilot archived decimal values with nine significant digits.
    for key in pilot.columns:
        if actual[key].dtype.kind == "b":
            np.testing.assert_array_equal(actual[key], pilot[key])
        else:
            np.testing.assert_allclose(actual[key], pilot[key], atol=1e-7, rtol=5e-9)
    archived = pd.read_csv(ROOT / "outputs/investigation/network_transfer/counterfactuals/counterfactuals.csv")
    old = archived.query("panel == 'arrival' and horizon == 40 and dx_m == 15").sort_values("tau")
    check = actual.query("a == 2 and b == 4 and downstream_age == 0 and horizon == 40").sort_values("tau")
    np.testing.assert_array_equal(old.tau, check.tau)
    np.testing.assert_allclose(old.network_gap, check.optimal_ctm_gap, atol=EPS, rtol=0)
    measured = pilot.select_dtypes("number").columns
    errors = (actual[measured] - pilot[measured]).abs().max()
    return dict(rows=len(actual), archived_age_zero=len(old), max_pilot_delta_difference=float(
        errors[[k for k in errors.index if "_gap" in k]].max()))


def legal_sequences(signal, horizon, prefix=()):
    """Enumerate by advancing the real automaton, separately from _patterns."""
    if horizon == 0:
        yield prefix
        return
    for action in np.flatnonzero(signal.legal_actions()):
        following = copy.copy(signal)
        following.step(int(action))
        yield from legal_sequences(following, horizon - 1, (*prefix, int(action)))


def replay(tau, offset, sequence, save=False):
    env = initial(tau, offset)
    rows, departed = [], np.zeros(3)
    green_windows = fixed_green_windows(offset, end=len(sequence))
    for t, first in enumerate(sequence):
        second = FIXED.act(env.view(1))
        step = env.step((first, second), (0., 0., 0.))
        expected_green = any(lo <= t < hi for lo, hi in green_windows)
        assert bool(step["served"][1] == 0) == expected_green
        if save:
            rows.append(dict(t=t, phase_j1=int(step["phases"][0]), phase_j2=int(step["phases"][1]),
                             action_j1=first, action_j2=second, f12=step["flux"][A1, -1],
                             exit_b1=step["sink"][0], exit_a2=step["sink"][1], exit_b2=step["sink"][2],
                             cumulative_exit_before=float(departed.sum()), mass_before=step["mass"],
                             receiving_a2=step["receiving"], mass_residual=step["residual"]))
        assert not step["blocked"]
        departed += step["sink"]
    return env.cost, rows


def exhaustive_replay(case):
    tau, offset = case
    init = initial(tau, offset)
    best = {0: (np.inf, ()), 1: (np.inf, ())}
    counts = {0: 0, 1: 0}
    for sequence in legal_sequences(init.signals[0], HORIZON):
        first = sequence[0]
        counts[first] += 1
        cost, _ = replay(tau, offset, sequence)
        if cost < best[first][0] - EPS:
            best[first] = cost, sequence
    observed = run_case(2., 4., tau, offset)
    gap = best[1][0] - best[0][0]
    assert sum(counts.values()) == observed["schedules"]
    np.testing.assert_allclose(gap, observed["optimal_ctm_gap"], atol=EPS, rtol=0)
    records = []
    row = dict(offset=offset, tau=tau, exhaustive_gap=gap, vector_ctm_gap=observed["optimal_ctm_gap"])
    for first, name in ((0, "keep"), (1, "switch")):
        cost, schedule = best[first]
        row[f"{name}_cost"] = cost
        row[f"{name}_n"] = counts[first]
        row[f"{name}_switch_times"] = json.dumps([t for t, action in enumerate(schedule) if action])
        _, log = replay(tau, offset, schedule, save=True)
        records.extend(dict(offset=offset, tau=tau, family="optimized", first=name, **step)
                       for step in log)
    by_branch = pd.DataFrame(records).pivot(index="t", columns="first", values="cumulative_exit_before")
    departure_gap = float((by_branch.keep - by_branch.switch).sum())
    np.testing.assert_allclose(gap, departure_gap, atol=EPS, rtol=0)
    row["departure_identity_gap"] = departure_gap
    for name, pattern in zip(("keep", "switch"), plans(init.cfg, 2., 4., tau, HORIZON)):
        sequence = schedule_actions(pattern)
        cost, log = replay(tau, offset, sequence, save=True)
        records.extend(dict(offset=offset, tau=tau, family="two_plan", first=name, **step)
                       for step in log)
        row[f"two_plan_{name}_cost"] = cost
        row[f"two_plan_{name}_switch_times"] = json.dumps([t for t, action in enumerate(sequence) if action])
    np.testing.assert_allclose(row["two_plan_switch_cost"] - row["two_plan_keep_cost"],
                               observed["paired_ctm_gap"], atol=EPS, rtol=0)
    return row, records


def decision(value):
    return np.where(np.abs(value) <= EPS, 0, np.where(value < 0, -1, 1))


def frozen_check(rows, outputs):
    manifest = json.loads((ROOT / "outputs/investigation/final_diagnostics/run.json").read_text())
    checkpoints = ["dqn", "rate_free_513", "rate_free_514", "rate_free_515"]
    available = {}
    for name in checkpoints:
        spec = manifest["checkpoints"][name]
        path = ROOT / spec["path"]
        if path.exists():
            assert sha(path) == spec["sha256"], name
            available[name] = (load_dqn(path, initial(0, 0).cfg), spec)
    assert "dqn" in available
    results = []
    for tau in TAUS:
        for name, (policy, spec) in available.items():
            observe_rates = spec["kind"] != "rate_free"
            baseline = None
            expected_scores = None
            for row in [r for r in rows if r["tau"] == tau]:
                offset = row["downstream_age"]
                view = initial(tau, offset).view(0, observe_rates=observe_rates)
                observation = view.observation()
                legal = view.signal.legal_actions()
                with torch.inference_mode():
                    scores = policy.net(torch.from_numpy(observation)).numpy()
                action = policy.act(view)
                if baseline is None:
                    baseline = observation.copy()
                    expected_scores = scores.copy()
                    expected_legal = legal.copy()
                np.testing.assert_array_equal(observation, baseline)
                np.testing.assert_array_equal(scores, expected_scores)
                np.testing.assert_array_equal(legal, expected_legal)
                assert legal.all()
                results.append(dict(model=name, tau=tau, offset=offset, action=action,
                                    q_keep=float(scores[0]), q_switch=float(scores[1]),
                                    observation_sha256=hashlib.sha256(observation.tobytes()).hexdigest(),
                                    ctm_gap=row["optimal_ctm_gap"]))
    pd.DataFrame(results).to_csv(outputs / "frozen_phase_pairs.csv", index=False)
    return {name: spec for name, (_, spec) in available.items()}


def plot(rows, out):
    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6), layout="constrained", sharex=True)
    titles = ("Continuous two-plan gap", "Optimized CTM gap", "First-action comparison")
    keys = ("continuous_gap", "optimal_ctm_gap")
    lim = max(frame[list(keys)].abs().max().max(), 1.)
    from matplotlib.colors import ListedColormap, SymLogNorm

    for i, (label, direction) in enumerate((("Closing", 14), ("Reopening", 48))):
        data = frame[frame.boundary == label]
        meshes = [data.pivot(index="downstream_age", columns="tau", values=k) for k in keys]
        for j, table in enumerate(meshes):
            img = axes[i, j].pcolormesh(table.columns, table.index, table.to_numpy(), shading="nearest",
                                       cmap="RdBu_r", norm=SymLogNorm(2, vmin=-lim, vmax=lim))
            values = table.to_numpy()
            if values.min() < -EPS and values.max() > EPS:
                axes[i, j].contour(table.columns, table.index, values, levels=[0], colors="black",
                                   linewidths=1.1)
        first, last = (decision(m.to_numpy()) for m in meshes)
        agreement = np.where(first == last, 0, np.where((first == 0) | (last == 0), 1, 2))
        cls = axes[i, 2].pcolormesh(meshes[0].columns, meshes[0].index, agreement, shading="nearest",
                                   cmap=ListedColormap(["#e1e4e6", "#e8b247", "#834d93"]), vmin=-.5, vmax=2.5)
        for ax in axes[i]:
            lo, hi = ax.get_ylim()
            ax.plot(TAUS, direction - np.asarray(TAUS), color="#202020", ls=":", lw=1.4)
            ax.set_ylim(lo, hi)
            ax.set_xticks(TAUS)
        axes[i, 0].set_ylabel(f"{label} window\nJ2 cycle offset [s]")
    for column, title in enumerate(titles):
        axes[0, column].set_title(title, fontsize=11)
        axes[1, column].set_xlabel("J1 platoon front delay [s]")
    color = fig.colorbar(img, ax=axes[:, :2], shrink=.9,
                         ticks=[-40, -10, -2, 0, 2, 10, 40], format="%g")
    color.set_label("Switch minus keep [vehicle-s]")
    color = fig.colorbar(cls, ax=axes[:, 2], shrink=.9, ticks=[0, 1, 2])
    color.ax.set_yticklabels(["Same", "Tie differs", "Opposite"])
    for fmt in ("pdf", "png"):
        fig.savefig(out / f"boundary_landscapes.{fmt}", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    pilot = verify_pilot(args.pilot_run)
    rows = []
    for label, offsets in (("Closing", CLOSING), ("Reopening", REOPENING)):
        for offset in offsets:
            for tau in TAUS:
                rows.append(dict(boundary=label, **run_case(2., 4., tau, offset)))
    table = pd.DataFrame(rows)
    table.to_csv(args.output / "boundary_cases.csv", index=False)
    # An archived early/late pair is a direct equality check even outside the panel.
    checks = rows + [run_case(2., 4., 3, offset) for offset in (0, 18)]
    torch.set_num_threads(1)
    checkpoints = frozen_check(checks, args.output)
    with mp.Pool(6) as pool:
        replayed = pool.map(exhaustive_replay, REPLAY_CASES)
    pd.DataFrame([row for row, _ in replayed]).to_csv(args.output / "schedule_audit.csv", index=False)
    pd.DataFrame([row for _, log in replayed for row in log]).to_csv(args.output / "winning_flux.csv", index=False)
    group_summary = {}
    for label, data in table.groupby("boundary"):
        ctm = decision(data.optimal_ctm_gap)
        predicted = decision(data.continuous_gap)
        group_summary[label] = dict(**summarize(data.to_dict("records")),
                                    three_way_agreement=int(np.sum(ctm == predicted)),
                                    opposite_nonzero=int(np.sum(ctm * predicted == -1)),
                                    tie_mismatches=int(np.sum((ctm == 0) != (predicted == 0))))
    summary = dict(pilot=pilot, boundary=group_summary, checkpoints=checkpoints,
                   horizon_s=HORIZON, python=platform.python_version(), numpy=np.__version__,
                   torch=str(torch.__version__), source_sha256={file: sha(ROOT / file) for file in (
                       "scripts/network_theory_audit.py", "scripts/network_theory_study.py",
                       "traffic_cps/network.py", "traffic_cps/network_theory.py")})
    (args.output / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(rows, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
