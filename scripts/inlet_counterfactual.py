#!/usr/bin/env python3
"""Matched inlet placements and a same-density entrance-cap intervention."""
import argparse
import csv
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from physical_chain import ROOT, block, config, arrival_curve_costs
from traffic_cps.arrival_rule import ArrivalCurveRule
from traffic_cps.bellman import BellmanSwitch, ReducedConfig
from traffic_cps.core import CTMIntersection
from traffic_cps.planner import _patterns, schedule_actions, simulate

EPS = 1e-8
BASE = (1, 40)
REFINEMENTS = ((2, 40), (4, 40), (1, 50), (4, 50))
LENGTH = 150
CLOSURE_SECONDS = 4
INFLOW = {"dry": (0., 0., 0.), "moderate": (.20, .22, 2.), "high": (.30, .22, 2.)}


@dataclass(frozen=True)
class Case:
    age: int
    green: int
    red: int
    demand: str


def density_pair(cfg, green, red):
    """Move a 15 m jam slab between [0,15] and [45,60] on approach A."""
    jam = cfg.jam_density
    stopped_green = block(cfg, LENGTH, green / jam, jam)
    stopped_red = block(cfg, LENGTH, red / jam, jam)
    opened = np.array([stopped_green + block(cfg, 60, 15, jam), stopped_red])
    blocked = np.array([stopped_green + block(cfg, 15, 15, jam), stopped_red])
    np.testing.assert_allclose(opened.sum(axis=1) * cfg.dx, [green + 2.25, red])
    np.testing.assert_allclose(opened.sum(axis=1), blocked.sum(axis=1))
    np.testing.assert_array_equal(opened[:, -int(45 / cfg.dx):], blocked[:, -int(45 / cfg.dx):])
    return {"open": opened, "blocked": blocked, "metered": opened}


def first_costs(costs, switches):
    return float(costs[~switches].min()), float(costs[switches].min())


def preference(row):
    gap = row["ctm_switch"] - row["ctm_keep"]
    return int(gap > EPS) - int(gap < -EPS)


def opposite(first, second):
    return preference(first) * preference(second) == -1


def write_table(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def evaluate(case, scale, horizon, reduced=None):
    cfg = config(LENGTH, scale)
    alpha_a, alpha_b, q = INFLOW[case.demand]
    source = np.array([q, 0.])
    patterns = _patterns(case.age, horizon, 8, 40, 5, 1)
    switches = patterns[:, 0] < 0
    served = np.repeat(patterns, scale, axis=1)
    rates = np.tile([alpha_a, alpha_b], (horizon * scale, 1))
    caps = np.full_like(rates, cfg.capacity)
    caps[:CLOSURE_SECONDS * scale, 0] = 0.
    profiles = density_pair(cfg, case.green, case.red)
    rows, curves = {}, {}
    for view, rho in profiles.items():
        costs = simulate(rho, source, served, rates, cfg,
                         entrance_caps=caps if view == "metered" else None)
        keep, switch = first_costs(costs, switches)
        row = dict(age_s=case.age, green_stopline_mass=case.green, red_mass=case.red,
                   demand=case.demand, dx_m=cfg.dx, dt_s=cfg.dt, horizon_s=horizon,
                   view=view, ctm_keep=keep, ctm_switch=switch, ctm_delta=switch - keep,
                   initial_inlet_supply=0. if view == "metered" else
                   min(cfg.capacity, cfg.wave_speed * (cfg.jam_density - rho[0, 0])),
                   winning_schedule_peak_source="", max_mass_residual="",
                   reduced_delta="", arrival_bellman_delta="", adb_delta="")
        if (scale, horizon) == BASE and view != "metered":
            env = CTMIntersection(cfg)
            env.reset(profile="constant", demand=[alpha_a, alpha_b], initial_density=rho)
            env.signal.elapsed = case.age
            env.source_queue = source.copy()
            rule = ArrivalCurveRule(horizon=horizon)
            curves[view] = rule.curves(env)
            point = arrival_curve_costs(curves[view], patterns, cfg.saturation_rate)
            point_keep, point_switch = first_costs(point, switches)
            adb = rule.costs(env)
            assert point_keep <= adb[1:].min() + EPS and point_switch <= adb[0] + EPS
            row.update(
                reduced_delta=reduced.delta(case.green + 2.25 + q, case.red, age=case.age),
                arrival_bellman_delta=point_switch - point_keep,
                adb_delta=float(adb[0] - adb[1:].min()),
            )
            # Independently replay the winning schedule through the audited environment.
            best = int(costs.argmin())
            for action in schedule_actions(patterns[best]):
                env.step(action)
            np.testing.assert_allclose(env.total_vehicle_seconds, costs[best], atol=EPS, rtol=0)
            row["max_mass_residual"] = max(abs(s["mass_error"]) for s in env.signal_history)
            row["winning_schedule_peak_source"] = max(s["source_queue"][0] for s in env.signal_history)
        rows[view] = row
    if curves:
        np.testing.assert_allclose(curves["open"], curves["blocked"], atol=EPS, rtol=0)
    if case.demand == "dry":
        np.testing.assert_allclose([rows["open"]["ctm_keep"], rows["open"]["ctm_switch"]],
                                   [rows["metered"]["ctm_keep"], rows["metered"]["ctm_switch"]],
                                   atol=EPS, rtol=0)
    return rows


def dqn_probe(case, views, output):
    """Only probe placement pairs with a robust CTM reversal."""
    import torch
    from traffic_cps.rl import load_dqn

    cfg = config(LENGTH, 1)
    policy = load_dqn(ROOT / "outputs/final/dqn.pt", cfg)
    predictions = []
    for item, reference in zip(case, views):
        a, b, q = INFLOW[item.demand]
        for view, rho in density_pair(cfg, item.green, item.red).items():
            if view == "metered":
                continue
            env = CTMIntersection(cfg)
            env.reset(profile="constant", demand=[a, b], initial_density=rho)
            env.signal.elapsed = item.age
            env.source_queue[0] = q
            assert env.signal.legal_actions().all()
            with torch.inference_mode():
                values = policy.net(torch.as_tensor(env.observation()))
            gap = reference[view]["ctm_delta"]
            action = policy.act(env)
            predictions.append(dict(age_s=item.age, green_mass=item.green, red_mass=item.red,
                                    demand=item.demand, view=view, dqn_action=action,
                                    dqn_reward_gap=float(values[1] - values[0]), ctm_delta=gap,
                                    ctm_regret=max(0., gap if action else -gap)))
    write_table(output / "dqn_actions.csv", predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    reduced = {name: BellmanSwitch(ReducedConfig(lam_a=a, lam_b=b, dt=1., green_min=8,
                                                green_max=40, clearance=5), horizon=BASE[1])
               for name, (a, b, _) in INFLOW.items()}
    cases = [Case(*key) for key in product((8, 24), (0, 2), (2, 4, 6, 8, 10), INFLOW)]
    screening, refinement, retained, retained_values = [], [], [], []
    by_demand = {name: dict(cases=0, placement_flips=0, inlet_cap_flips=0,
                            robust_placement_flips=0, robust_inlet_cap_flips=0,
                            max_placement_gap_change=0., max_inlet_cap_gap_change=0.)
                 for name in INFLOW}
    for case in cases:
        base = evaluate(case, *BASE, reduced=reduced[case.demand])
        screening.extend(base.values())
        count = by_demand[case.demand]
        count["cases"] += 1
        candidates = []
        for view, label in (("blocked", "placement"), ("metered", "inlet_cap")):
            change = abs(base[view]["ctm_delta"] - base["open"]["ctm_delta"])
            key = f"max_{label}_gap_change"
            count[key] = max(count[key], change)
            if opposite(base["open"], base[view]):
                candidates.append((view, label))
                count[f"{label}_flips"] += 1
        if not candidates:
            continue
        checks = [evaluate(case, *settings) for settings in REFINEMENTS]
        for check in checks:
            refinement.extend(check.values())
        for view, label in candidates:
            robust = all(preference(check[name]) == preference(base[name])
                         for check in checks for name in ("open", view))
            if robust:
                count[f"robust_{label}_flips"] += 1
                if view == "blocked":
                    retained.append(case)
                    retained_values.append(base)
    write_table(args.output / "screen.csv", screening)
    write_table(args.output / "refinement.csv", refinement)
    if retained:
        dqn_probe(retained, retained_values, args.output)
    summary = dict(platform=platform.system(), python=platform.python_version(), numpy=np.__version__,
                   cases=len(cases), horizon_s=BASE[1],
                   closure_s=CLOSURE_SECONDS, refinements=REFINEMENTS, by_demand=by_demand,
                   dqn_cases=len(retained))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
