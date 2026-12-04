#!/usr/bin/env python3
"""Independent boundary checks and matched PDE/Bellman/DQN counterfactuals."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from traffic_cps.arrival_rule import ArrivalCurveRule
from traffic_cps.bellman import BellmanSwitch, ReducedConfig
from traffic_cps.core import CTMIntersection, TrafficConfig
from traffic_cps.evaluation import evaluate_policies
from traffic_cps.planner import _patterns, simulate
from traffic_cps.policies import FixedTime, MaxPressure
from traffic_cps.rl import load_dqn, train_dqn

HORIZON, AGE, GAMMA = 40, 8, .995
SCALES = (1, 2, 4, 8)
DQN_SEEDS = (513, 913, 1313)
N_STEPS = (1, 8)
TEST_SEEDS = tuple(range(4101, 4113))
EPS = 1e-9
REFERENCE = ROOT / "outputs/final/dqn.pt"


def config(length, scale):
    return TrafficConfig(
        n_cells=int(length / 15) * scale, dx=15 / scale, dt=1 / scale,
        green_min=8 * scale, green_max=40 * scale,
        yellow=3 * scale, all_red=2 * scale,
        horizon=HORIZON * scale, stochastic_arrivals=False,
    )


def block(cfg, right, length, density):
    """Cell averages of a uniform block ending at a physical position."""
    left = np.arange(cfg.n_cells) * cfg.dx
    overlap = np.minimum(left + cfg.dx, right) - np.maximum(left, right - length)
    return density * np.maximum(overlap, 0.) / cfg.dx


def boundary_checks(output):
    rows, release_rows = [], []
    shock_speed = -0.30 / (.15 - .02)
    exact_front = 600 + shock_speed * 30
    for scale in SCALES:
        cfg = config(600, scale)
        env = CTMIntersection(cfg)
        env.reset(profile="constant", demand=[.30, .30],
                  initial_density=np.full((2, cfg.n_cells), .02))
        for _ in range(30 * scale):
            env.step(0)
        expected_red = .02 + block(cfg, 600, 600 - exact_front, .13)
        green_error = np.max(np.abs(env.density[0] - .02))
        residual = max(abs(row["mass_error"]) for row in env.signal_history)
        np.testing.assert_allclose(env.cumulative_departures, [9., 0.], atol=1e-10)
        np.testing.assert_allclose(env.road_vehicle_count, [12., 21.], atol=1e-10)
        assert green_error < 1e-10 and residual < 1e-10
        rows.append(dict(dx_m=cfg.dx, dt_s=cfg.dt, exact_red_front_m=exact_front,
                         green_density_max_error=green_error, mass_residual_veh=residual,
                         red_l1_error_veh=np.abs(env.density[1] - expected_red).sum() * cfg.dx))
        # Opening a jammed road sends a clearing disturbance upstream at w.
        env.reset(profile="constant", demand=[0., 0.],
                  initial_density=np.full((2, cfg.n_cells), cfg.jam_density))
        for _ in range(20 * scale):
            env.step(0)
        np.testing.assert_allclose(env.cumulative_departures, [20 * cfg.saturation_rate, 0.], atol=1e-10)
        expected_green = cfg.jam_density - block(cfg, 600, 20 * cfg.wave_speed,
                                                 cfg.saturation_rate / cfg.wave_speed)
        release_rows.append(dict(dx_m=cfg.dx, dt_s=cfg.dt,
                                 exact_front_m=600 - 20 * cfg.wave_speed,
                                 departure_veh=float(env.cumulative_departures[0]),
                                 l1_error_veh=np.abs(env.density[0] - expected_green).sum() * cfg.dx))
    pd.DataFrame(rows).to_csv(output / "red_shock.csv", index=False)
    pd.DataFrame(release_rows).to_csv(output / "green_release.csv", index=False)

    # Start with a jammed red approach. Its entrance cannot accept the new arrivals.
    cfg = config(150, 1)
    env = CTMIntersection(cfg)
    env.reset(profile="constant", demand=[0., .30],
              initial_density=np.vstack([np.zeros(cfg.n_cells), np.full(cfg.n_cells, cfg.jam_density)]))
    env.step(0)
    np.testing.assert_allclose(env.source_queue, [0., .30], atol=1e-12)
    np.testing.assert_allclose(env.road_vehicle_count, [0., 22.5], atol=1e-12)
    return dict(initial_red_jam_mass=22.5, red_source_after_one_step=float(env.source_queue[1]))


def arrival_curve_costs(curves, patterns, service):
    """Use ADB's queues and cost, with every legal continuation."""
    backlog = np.zeros((len(patterns), 2))
    costs = np.zeros(len(patterns))
    for t, arrival in enumerate(np.asarray(curves).T):
        backlog += arrival
        discharge = (patterns[:, t, None] == np.arange(2)) * service
        backlog -= np.minimum(backlog, discharge)
        costs += backlog.sum(axis=1)
    return costs


def counterfactuals(output, models):
    rows, predictions = [], []
    base = config(150, 1)
    patterns = _patterns(AGE, HORIZON, base.green_min, base.green_max, 5, 1)
    switch = patterns[:, 0] < 0
    rule = ArrivalCurveRule(horizon=HORIZON)
    rates = {"platoon": (0., 0.), "jam": (.16, .16)}
    # The remaining service clock and aggregate clearance match the CTM here.
    reduced = {case: BellmanSwitch(ReducedConfig(lam_a=a, lam_b=b, dt=1.,
                                               green_min=8, green_max=40, clearance=5),
                                    horizon=HORIZON) for case, (a, b) in rates.items()}
    scenarios = [("platoon", a, b, tau) for a in (1, 3) for b in (2, 4, 8)
                 for tau in range(9) if tau * 15 + a / base.critical_density <= 150]
    # Both jam placements give ADB the same all-congested mass at t=0.
    scenarios += [("jam", 13.5, b, tau) for b in (2., 4., 8., 12., 14., 16., 18., 20.)
                  for tau in (0, 4)]
    for case, a, b, tau in scenarios:
        source = np.array([2., 0.]) if case == "jam" else np.zeros(2)
        reduced_delta = reduced[case].delta(a + source[0], b + source[1], age=AGE)
        for scale in SCALES[:3]:
            cfg = config(150, scale)
            density = cfg.jam_density if case == "jam" else cfg.critical_density
            rho = np.array([block(cfg, 150 - 15 * tau, a / density, density),
                            block(cfg, 150, b / cfg.jam_density, cfg.jam_density)])
            np.testing.assert_allclose(rho.sum(axis=1) * cfg.dx, [a, b], atol=1e-10)
            served = np.repeat(patterns, scale, axis=1)
            arrivals = np.tile(rates[case], (HORIZON * scale, 1))
            cost = simulate(rho, source, served, arrivals, cfg)
            discounted = simulate(rho, source, served, arrivals, cfg, discount_per_second=GAMMA)
            best_keep, best_switch = cost[~switch].min(), cost[switch].min()
            gap = best_switch - best_keep
            row = dict(case=case, green_veh=a, red_veh=b, offset_cells_at_base=tau,
                       dx_m=cfg.dx, dt_s=cfg.dt, horizon_s=HORIZON, initial_green_s=AGE,
                       rate_green=rates[case][0], rate_red=rates[case][1], green_source_veh=source[0],
                       green_inlet_supply=float(min(cfg.capacity, cfg.wave_speed * (cfg.jam_density - rho[0, 0]))),
                       keep_veh_s=best_keep, switch_veh_s=best_switch, ctm_delta_veh_s=gap,
                       ctm_action=int(gap < -EPS),
                       discounted_delta_veh_s=discounted[switch].min() - discounted[~switch].min(),
                       reduced_delta_veh_s=reduced_delta)
            if case == "platoon":
                row["two_plan_threshold_s"] = a * (10 + max(8 - b / cfg.saturation_rate, 0)) / (a + b)
            if scale == 1:
                env = CTMIntersection(cfg)
                env.reset(profile="constant", demand=rates[case], initial_density=rho)
                env.source_queue = source.copy()
                env.signal.elapsed = AGE
                adb = rule.costs(env)
                point = arrival_curve_costs(rule.curves(env), patterns, cfg.saturation_rate)
                row["arrival_bellman_delta_veh_s"] = point[switch].min() - point[~switch].min()
                row["adb_delta_veh_s"] = adb[0] - adb[1:].min()
                for name, model in models.items():
                    with torch.inference_mode():
                        values = model.net(torch.as_tensor(env.observation())).numpy()
                    action = model.act(env)
                    predictions.append(dict(case=case, green_veh=a, red_veh=b, offset_cells_at_base=tau,
                                            model=name, dqn_reward_gap=float(values[1] - values[0]),
                                            action=action, ctm_action=row["ctm_action"],
                                            discounted_ctm_action=int(row["discounted_delta_veh_s"] < -EPS),
                                            ctm_regret_veh_s=max(0., gap if action else -gap)))
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(output / "action_values.csv", index=False)
    pd.DataFrame(predictions).to_csv(output / "dqn_actions.csv", index=False)
    plot_chain(output, table)
    return len(patterns)


def plot_chain(output, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    case = table.query("case == 'platoon' and green_veh == 1 and red_veh == 4")
    for dx, group in case.groupby("dx_m", sort=False):
        axes[0].plot(group.offset_cells_at_base, group.ctm_delta_veh_s, "o-",
                     ms=3, label=f"CTM, {dx:g} m cells")
    coarse = case[case.dx_m == 15]
    axes[0].axvline(coarse.two_plan_threshold_s.iloc[0], color="0.45", linestyle=":",
                    label="Two-plan threshold")
    axes[0].plot(coarse.offset_cells_at_base, coarse.reduced_delta_veh_s, "--",
                 color="0.2", label="Count-only Bellman")
    axes[0].set(title="(a) Matched-count platoons", xlabel="Platoon front delay [s]",
                ylabel="Switch cost minus keep cost [vehicle-s]")
    jam = table.query("case == 'jam' and dx_m == 15")
    for offset, group in jam.groupby("offset_cells_at_base"):
        axes[1].plot(group.red_veh, group.ctm_delta_veh_s, "o-",
                     ms=3, label="CTM, inlet open" if offset == 0 else "CTM, inlet blocked")
    unique = jam[jam.offset_cells_at_base == 0]
    axes[1].plot(unique.red_veh, unique.arrival_bellman_delta_veh_s, "s--",
                 ms=3, label="Arrival-curve Bellman, both placements")
    axes[1].set(title="(b) Matched congested placements", xlabel="Red queue [vehicles]")
    for ax in axes:
        ax.axhline(0, color="0.55", linewidth=.7)
        ax.legend(frameon=False, fontsize=7)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(output / "physical_chain.pdf")
    plt.close(fig)


def learning(output, episodes):
    cfg = TrafficConfig()
    models = {}
    for seed in DQN_SEEDS:
        for n_step in N_STEPS:
            name = f"n{n_step}_s{seed}"
            checkpoint = output / f"{name}.pt"
            print(f"Training {name}", flush=True)
            model, logs = train_dqn(cfg, episodes=episodes, seed=seed,
                                    outfile=checkpoint, n_step=n_step)
            pd.DataFrame(logs).to_csv(output / f"{name}_training.csv", index=False)
            models[name] = model
    baselines = {"Fixed-time": FixedTime(24), "Max-pressure": MaxPressure(8),
                 "Committed": load_dqn(REFERENCE, cfg)}
    results = evaluate_policies({**baselines, **models}, cfg, seeds=TEST_SEEDS)
    results.to_csv(output / "held_out.csv", index=False)
    print(results.groupby("policy").total_vehicle_seconds.mean().to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory.")
    parser.add_argument("--study", choices=("physics", "learning"), default="physics")
    parser.add_argument("--episodes", type=int, default=180)
    parser.add_argument("--checkpoint-dir", type=Path, help="Include the learning study checkpoints in physics probes.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    settings = dict(study=args.study, episodes=args.episodes,
                    git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    numpy=np.__version__, torch=str(torch.__version__),
                    source_sha256={
                        file: hashlib.sha256((ROOT / file).read_bytes()).hexdigest()
                        for file in ("scripts/physical_chain.py", "traffic_cps/core.py",
                                     "traffic_cps/planner.py", "traffic_cps/rl.py")
                    })
    if args.study == "learning":
        settings.update(training_seeds=DQN_SEEDS, n_steps=N_STEPS, test_seeds=TEST_SEEDS)
        learning(args.output, args.episodes)
    else:
        models = {"Committed": load_dqn(REFERENCE)}
        if args.checkpoint_dir:
            for path in sorted(args.checkpoint_dir.glob("n*_s*.pt")):
                models[path.stem] = load_dqn(path)
        settings.update(boundary_checks=boundary_checks(args.output),
                        schedules=counterfactuals(args.output, models), discount=GAMMA)
    (args.output / "run.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
