#!/usr/bin/env python3
"""Does the arrival-curve delay balance (traffic_cps.arrival_rule) explain the exact planner?

Three checks, all against stored exact-planner results from INVESTIGATION.md §3-4:

1. Matched-count platoon states (outputs/investigation/platoon_rule/case_{G,R}.csv):
   the rule's first action against the exact planner's, state by state.
2. Closed loop on the report's 24 held-out cases (seeds 2101-2112 x {variable, wave},
   300 s) for 150, 300 and 600 m roads: ADB-full / ADB-stopped / ADB-stopline against the
   stored MPC and baseline episodes (outputs/investigation/spatial_value/episodes.csv).
   Three stored MPC-full episodes are re-run to confirm the comparison is exact.
   Mechanism decomposition: the rule with positions on one approach only
   (ADB-green-positions: full view of the green approach, stopped view of the red one;
   ADB-red-positions: the reverse).
3. Decision agreement along the max-pressure trajectories of
   outputs/investigation/spatial_value/agreement.csv (150 m): the rule's actions at the
   same states as the stored planner actions.

Writes outputs/investigation/arrival_rule/{platoon_states.csv, episodes.csv, agreement.csv, summary.json}.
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
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from traffic_cps.arrival_rule import ArrivalCurveRule  # noqa: E402
from traffic_cps.core import CTMIntersection, TrafficConfig  # noqa: E402
from traffic_cps.evaluation import rollout, unsignalized_reference  # noqa: E402
from traffic_cps.planner import CTMPlanner  # noqa: E402
from traffic_cps.policies import MaxPressure  # noqa: E402

INV = ROOT / "outputs/investigation"
OUT = INV / "arrival_rule"
TEST = [(p, s) for p in ("variable", "wave") for s in range(2101, 2113)]
VIEWS = ("full", "stopped", "stopline")
# mechanism decomposition: positions on one approach only (green-side view, red-side view)
HYBRID = {"ADB-green-positions": ("full", "stopped"), "ADB-red-positions": ("stopped", "full")}


def platoon_state(row):
    from platoon_rule import make_env, place_platoon, place_queue
    cfg = TrafficConfig(n_cells=int(row["n_cells"]), stochastic_arrivals=False)
    if row["case"] == "G":
        rA, rB = place_platoon(cfg, row["n_A"], row["tau"]), place_queue(cfg, row["n_B"])
    else:
        rA, rB = place_queue(cfg, row["n_A"]), place_platoon(cfg, row["n_B"], row["tau"])
    env = make_env(cfg, (row["lam_A"], row["lam_B"]), rA, rB)
    out = dict(row)
    for v in VIEWS:
        c = ArrivalCurveRule(v).costs(env)
        out[f"adb_{v}"] = bool(c[0] < c[1:].min() - 1e-9)
        out[f"adb_{v}_delta"] = float(c[0] - c[1:].min())
    return out


def episode(job):
    n, name, p, s = job
    if name == "Unsignalized":
        rec, _ = rollout(MaxPressure(0), TrafficConfig(n_cells=n), seed=s, profile=p)
        return dict(policy=name, n_cells=n, profile=p, seed=s, total_vehicle_seconds=unsignalized_reference(TrafficConfig(n_cells=n), seed=s, profile=p),
                    arrival_vehicles=rec["arrival_vehicles"], service_window_sat=True, boundary_queue_sat=True)
    if name == "MPC-full (re-run)":
        pol = CTMPlanner(horizon=60, grid=2)
    else:
        pol = ArrivalCurveRule(HYBRID.get(name, name.split("-", 1)[-1]))
    rec, _ = rollout(pol, TrafficConfig(n_cells=n), seed=s, profile=p)
    rec.update(policy=name, n_cells=n)
    return rec


def agreement(job):
    profile, seed, margin = job
    env = CTMIntersection(TrafficConfig()); env.reset(seed=seed, profile=profile)
    mp_ = MaxPressure(margin)
    rules = {v: ArrivalCurveRule(v) for v in VIEWS}
    rows = []
    while env.t < env.cfg.horizon:
        if env.signal.legal_actions().all():
            r = dict(profile=profile, seed=seed, t=env.t)
            for v, rule in rules.items():
                r[f"adb_{v}"] = rule.act(env)
            rows.append(r)
        env.step(mp_.act(env))
    return rows


def boot_ci(d, seeds, n=20000, rng=None):
    rng = rng or np.random.default_rng(513)
    u = np.unique(seeds)
    per = np.array([d[seeds == s].mean() for s in u])
    b = per[rng.integers(0, len(u), (n, len(u)))].mean(axis=1)
    return [round(float(np.percentile(b, 2.5)), 1), round(float(np.percentile(b, 97.5)), 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=18)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stored = pd.read_csv(INV / "spatial_value/episodes.csv")
    sv = json.loads((INV / "spatial_value/summary.json").read_text())
    margin10 = sv["selected_baselines"]["10"]["pressure_margin"]
    states = [r for c in ("G", "R") for r in pd.read_csv(INV / f"platoon_rule/case_{c}.csv").to_dict("records")]
    jobs = [(n, name, p, s) for n in (10, 20, 40) for name in [f"ADB-{v}" for v in VIEWS] + list(HYBRID) for p, s in TEST]
    jobs += [(n, "Unsignalized", p, s) for n in (10, 20, 40) for p, s in TEST]
    jobs += [(10, "MPC-full (re-run)", p, s) for p, s in TEST[:3]]
    with mp.Pool(a.workers) as pool:
        ps = pd.DataFrame(pool.map(platoon_state, states, chunksize=16))
        ep = pd.DataFrame(pool.map(episode, jobs, chunksize=1))
        ag = pd.DataFrame([r for rows in pool.map(agreement, [(p, s, margin10) for p, s in TEST]) for r in rows])
    ps.to_csv(OUT / "platoon_states.csv", index=False)

    rerun = ep[ep.policy == "MPC-full (re-run)"].merge(stored[stored.policy == "MPC-full"], on=["n_cells", "profile", "seed"])
    rerun_diff = float((rerun.total_vehicle_seconds_x - rerun.total_vehicle_seconds_y).abs().max())
    ep = ep[ep.policy != "MPC-full (re-run)"]
    ep.to_csv(OUT / "episodes.csv", index=False)
    cols = ["n_cells", "policy", "profile", "seed", "total_vehicle_seconds"]
    allep = pd.concat([stored[cols], ep[cols]], ignore_index=True)

    old_ag = pd.read_csv(INV / "spatial_value/agreement.csv")
    ag = old_ag.merge(ag, on=["profile", "seed", "t"], how="inner", validate="one_to_one")
    if len(ag) != len(old_ag):
        raise RuntimeError("replayed max-pressure trajectories do not match the stored decision states")
    ag.to_csv(OUT / "agreement.csv", index=False)

    summ = dict(rule="arrival-curve delay balance, horizon 60 s, exhaustive continuation",
                mpc_rerun_max_abs_difference=rerun_diff, platoon_states={}, closed_loop={}, agreement_150m={})
    for (case, n, lam), g in ps.groupby(["case", "n_cells", "lam_A"]):
        summ["platoon_states"][f"{case}_cells{n}_lam{lam}"] = dict(
            n=len(g), adb_full_vs_exact=round(float((g.adb_full == g.switch_full).mean()), 3),
            adb_stopline_vs_queue_view_planner=round(float((g.adb_stopline == g.switch_queue_view).mean()), 3),
            queue_view_planner_vs_exact=round(float((g.switch_queue_view == g.switch_full).mean()), 3))
    mism = ps[ps.adb_full != ps.switch_full]
    summ["platoon_states"]["overall"] = dict(n=len(ps), adb_full_vs_exact=round(float(1 - len(mism) / len(ps)), 4),
                                             mismatches=len(mism), max_abs_exact_delta_at_mismatch=round(float(mism.delta.abs().max()), 2) if len(mism) else None)
    for n in (10, 20, 40):
        w = allep[allep.n_cells == n].pivot_table(index=["profile", "seed"], columns="policy", values="total_vehicle_seconds")
        seeds = w.index.get_level_values(1).to_numpy()
        res = dict(mean_vehicle_seconds={k: round(float(v), 1) for k, v in w.mean().items()}, paired={})
        for x, y in [("ADB-full", "MPC-full"), ("ADB-stopped", "MPC-stopped"), ("ADB-stopline", "MPC-stopline"),
                     ("ADB-full", "ADB-stopped"), ("MPC-full", "MPC-stopped"), ("ADB-stopped", "Max-pressure"),
                     ("ADB-full", "Max-pressure"), ("Double-DQN", "ADB-full")]:
            if x in w and y in w:
                d = (w[x] - w[y]).to_numpy()
                res["paired"][f"{x} - {y}"] = dict(mean=round(float(d.mean()), 1), ci95_seed_cluster=boot_ci(d, seeds),
                                                   percent=round(float(100 * d.mean() / w[y].mean()), 2), wins=int((d < 0).sum()), n=len(d))
        free = w["Unsignalized"]
        arrivals = ep[(ep.n_cells == n) & (ep.policy == "Unsignalized")].set_index(["profile", "seed"]).arrival_vehicles.loc[w.index]
        res["mean_signal_delay_s_per_vehicle"] = {k: round(float((w[k] - free).mean() / arrivals.mean()), 2) for k in w if k != "Unsignalized"}
        for key, pr in res["paired"].items():
            x, y = key.split(" - ")
            pr["percent_of_delay"] = round(float(100 * (w[x] - w[y]).mean() / (w[y] - free).mean()), 2)
            pr["s_per_vehicle"] = round(float((w[x] - w[y]).mean() / arrivals.mean()), 2)
        st, fu = w["ADB-stopped"].mean(), w["ADB-full"].mean()
        res["decomposition_share_of_position_value"] = {k: round(float((st - w[k].mean()) / (st - fu)), 3) for k in HYBRID}
        summ["closed_loop"][str(n)] = res
    summ["closed_loop"]["all_monitors_satisfied_by_adb"] = bool(ep.service_window_sat.all() and ep.boundary_queue_sat.all())
    for v in VIEWS:
        summ["agreement_150m"][f"adb_{v} vs mpc_{v}"] = round(float((ag[f"adb_{v}"] == ag[f"mpc_{v}"]).mean()), 3)
    summ["agreement_150m"]["adb_full vs mpc_stopped"] = round(float((ag.adb_full == ag.mpc_stopped).mean()), 3)
    summ["agreement_150m"]["adb_full vs dqn"] = round(float((ag.adb_full == ag.dqn).mean()), 3)
    summ["agreement_150m"]["decision_states"] = len(ag)
    f = ag[ag.mpc_full != ag.mpc_stopped]
    summ["agreement_150m"]["states_where_positions_change_exact_action"] = dict(
        n=len(f), adb_full_matches_mpc_full=round(float((f.adb_full == f.mpc_full).mean()), 3),
        adb_stopped_matches_mpc_stopped=round(float((f.adb_stopped == f.mpc_stopped).mean()), 3))
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
