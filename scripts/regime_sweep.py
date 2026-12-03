#!/usr/bin/env python3
"""Regime map: when are vehicle positions worth something to the switch decision?

Value of positions = cost of a controller that sees only stopped (queued) vehicles minus
the cost of the same controller seeing the full road state, for two controllers:
the exact CTM planner (MPC, horizon 60 s, 2 s switch grid) and the arrival-curve rule
(ADB). Planning value = validation-tuned max-pressure minus the stopped-view planner.

Factors (main grid, lost time L = 5 s):
  road length        150 m (10 cells), 600 m (40 cells)
  arrival burstiness b = 0 (Poisson, constant rate), 0.5, 1 (platoons from an upstream
                     60 s fixed-time signal discharging at 0.5 veh/s; profile "platoon")
  mean demand        0.08, 0.12, 0.16, 0.20, 0.24 veh/s per approach (x(1 +/- d), d ~ U(-.15,.15)
                     per seed, opposite signs on the two approaches)
Lost-time grid: all-red 1, 2, 4, 7 s (L = 4, 5, 7, 10 s), b in {0, 1}, demand 0.16, both roads.

Every controller sees only the mean arrival rate. Test seeds 3101-3112, 600 s episodes;
max-pressure's margin is tuned per regime on validation seeds 1201-1206.

Predictions recorded before running (INVESTIGATION.md §7):
  P1 value of positions grows with burstiness;  P2 it vanishes near saturation;
  P3 it grows with lost time;                   P4 it is larger on the longer road.

Writes outputs/investigation/regime/{episodes.csv, tuning.csv, summary.csv}.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from traffic_cps.arrival_rule import ArrivalCurveRule  # noqa: E402
from traffic_cps.core import TrafficConfig  # noqa: E402
from traffic_cps.evaluation import rollout, unsignalized_reference  # noqa: E402
from traffic_cps.planner import CTMPlanner  # noqa: E402
from traffic_cps.policies import MaxPressure  # noqa: E402

OUT = ROOT / "outputs/investigation/regime"
TEST, VALID = range(3101, 3113), range(1201, 1207)
LEVELS, BURSTS, CELLS, ALL_RED = (0.08, 0.12, 0.16, 0.20, 0.24), (0.0, 0.5, 1.0), (10, 40), (1, 2, 4, 7)
MARGINS = (0, 1, 2, 3, 5, 8, 12, 16, 20, 30)
HORIZON = 600


def regimes():
    keys = {(n, b, lev, 2) for n in CELLS for b in BURSTS for lev in LEVELS}
    keys |= {(n, b, 0.16, ar) for n in CELLS for b in (0.0, 1.0) for ar in ALL_RED}
    return sorted(keys)


def demand(seed, level):
    d = np.random.default_rng([seed, 2026]).uniform(-0.15, 0.15)
    return [level * (1 + d), level * (1 - d)]


class FlipRecorder:
    """ADB-full, also recording where ADB-stopped would act differently (the mechanism)."""

    def __init__(self):
        self.full, self.stopped = ArrivalCurveRule("full"), ArrivalCurveRule("stopped")
        self.decisions = self.full_keeps = self.full_switches = 0

    def act(self, env):
        a = self.full.act(env)
        if env.signal.legal_actions().all():
            b = self.stopped.act(env)
            self.decisions += 1
            self.full_keeps += int(a == 0 and b == 1)
            self.full_switches += int(a == 1 and b == 0)
        return a


def make(name):
    if name.startswith("MP m="):
        return MaxPressure(int(name.split("=")[1]))
    if name == "MPC-full":
        return CTMPlanner(horizon=60, grid=2)
    if name == "MPC-stopped":
        return CTMPlanner(horizon=60, grid=2, aggregate="stopped")
    if name == "ADB-full":
        return FlipRecorder()
    if name == "ADB-stopped":
        return ArrivalCurveRule("stopped")
    if name == "ADB-green-positions":                   # positions on the green approach only
        return ArrivalCurveRule(("full", "stopped"))
    if name == "ADB-red-positions":                     # positions on the red approach only
        return ArrivalCurveRule(("stopped", "full"))
    raise ValueError(name)


def episode(job):
    (n, b, lev, ar), name, seed = job
    cfg = TrafficConfig(n_cells=n, all_red=ar, horizon=HORIZON)
    kw = dict(seed=seed, profile="platoon", demand=demand(seed, lev), platoon=dict(burst=b))
    if name == "Unsignalized":       # no-conflict reference on the same arrival stream, and the arrival count
        rec, _ = rollout(MaxPressure(0), cfg, **kw)
        return dict(n_cells=n, burst=b, level=lev, all_red=ar, policy=name, seed=seed,
                    total_vehicle_seconds=unsignalized_reference(cfg, **kw), arrival_vehicles=rec["arrival_vehicles"],
                    service_window_sat=True, boundary_queue_sat=True)
    pol = make(name)
    rec, _ = rollout(pol, cfg, seed=seed, profile="platoon", demand=demand(seed, lev), platoon=dict(burst=b))
    out = dict(n_cells=n, burst=b, level=lev, all_red=ar, policy=name, seed=seed,
               mp_margin=int(name.split("=")[1]) if name.startswith("MP m=") else None,
               total_vehicle_seconds=rec["total_vehicle_seconds"], throughput=rec["throughput_vehicles"],
               switches=rec["switches"], service_window_sat=rec["service_window_sat"],
               boundary_queue_sat=rec["boundary_queue_sat"], max_external_queue=rec["max_external_queue"])
    if isinstance(pol, FlipRecorder):
        out.update(decisions=pol.decisions, full_keeps=pol.full_keeps, full_switches=pol.full_switches)
    return out


def boot(d, n=10000, rng=None):
    rng = rng or np.random.default_rng(513)
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def summarize(ep, tune):
    rows = []
    for key, e in ep.groupby(["n_cells", "burst", "level", "all_red"]):
        w = e.pivot_table(index="seed", columns="policy", values="total_vehicle_seconds")
        t = tune[(tune[["n_cells", "burst", "level", "all_red"]] == key).all(axis=1)]
        r = dict(zip(["n_cells", "burst", "level", "all_red"], key))
        r["lost_time_s"] = 3 + key[3]
        r["mp_margin"] = int(t.groupby("policy").total_vehicle_seconds.mean().idxmin().split("=")[1])
        for p in ("MP", "MPC-stopped", "MPC-full", "ADB-stopped", "ADB-full", "Unsignalized"):
            r[f"mean_{p}"] = round(float(w[p].mean()), 1)
        free = w["Unsignalized"]
        arrivals = e[e.policy == "Unsignalized"].set_index("seed").arrival_vehicles.loc[w.index]
        for tag, x, y in (("pos_value_mpc", "MPC-stopped", "MPC-full"), ("pos_value_adb", "ADB-stopped", "ADB-full"),
                          ("plan_value", "MP", "MPC-stopped")):
            d = (w[x] - w[y]).to_numpy()
            lo, hi = boot(d)
            r[f"{tag}_pct"] = round(100 * d.mean() / w[x].mean(), 2)
            r[f"{tag}_ci_lo_pct"], r[f"{tag}_ci_hi_pct"] = round(100 * lo / w[x].mean(), 2), round(100 * hi / w[x].mean(), 2)
            r[f"{tag}_wins"] = int((d > 0).sum())
            # the same difference as a share of the signal delay of the worse controller, and per vehicle
            dl = (w[x] - free).mean()
            r[f"{tag}_delay_pct"] = round(100 * d.mean() / dl, 2)
            r[f"{tag}_delay_ci_lo_pct"], r[f"{tag}_delay_ci_hi_pct"] = round(100 * lo / dl, 2), round(100 * hi / dl, 2)
            r[f"{tag}_s_per_vehicle"] = round(float(d.mean() / arrivals.mean()), 2)
        if "ADB-green-positions" in w and "ADB-red-positions" in w:
            gap = w["ADB-stopped"].mean() - w["ADB-full"].mean()
            for k in ("ADB-green-positions", "ADB-red-positions"):
                r[f"share_{k[4:].replace('-', '_')}"] = round(float((w["ADB-stopped"].mean() - w[k].mean()) / gap), 3) if gap > 0 else None
        r["adb_minus_mpc_full_pct"] = round(100 * float((w["ADB-full"] - w["MPC-full"]).mean() / w["MPC-full"].mean()), 2)
        r["adb_minus_mpc_full_delay_pct"] = round(100 * float((w["ADB-full"] - w["MPC-full"]).mean() / (w["MPC-full"] - free).mean()), 2)
        r["adb_minus_mpc_full_s_per_vehicle"] = round(float((w["ADB-full"] - w["MPC-full"]).mean() / arrivals.mean()), 2)
        f = e[e.policy == "ADB-full"]
        r["flip_rate_keep"] = round(float(f.full_keeps.sum() / f.decisions.sum()), 4)
        r["flip_rate_switch"] = round(float(f.full_switches.sum() / f.decisions.sum()), 4)
        r["mean_delay_MPC-full_s_per_vehicle"] = round(float((w["MPC-full"] - free).mean() / arrivals.mean()), 2)
        r["mean_delay_MPC-stopped_s_per_vehicle"] = round(float((w["MPC-stopped"] - free).mean() / arrivals.mean()), 2)
        r["monitors_ok_all"] = bool(e.service_window_sat.all() and e.boundary_queue_sat.all())
        r["service_failures"] = {p: int((~g.service_window_sat.astype(bool)).sum()) for p, g in e.groupby("policy") if (~g.service_window_sat.astype(bool)).any()} or ""
        r["max_external_queue"] = round(float(e.max_external_queue.max()), 1)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=18)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    keys = regimes()
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        tj = [(k, f"MP m={m}", s) for k in keys for m in MARGINS for s in VALID]
        tune = pd.DataFrame(pool.map(episode, tj, chunksize=8))
        tune.to_csv(OUT / "tuning.csv", index=False)
        best = {}
        for k in keys:
            t = tune[(tune.n_cells == k[0]) & (tune.burst == k[1]) & (tune.level == k[2]) & (tune.all_red == k[3])]
            best[k] = t.groupby("policy").total_vehicle_seconds.mean().idxmin()
        print(f"tuned {len(keys)} regimes in {time.time() - t0:.0f} s", flush=True)
        jobs = [(k, name, s) for k in keys for name in ("MPC-full", "MPC-stopped") for s in TEST]
        jobs.sort(key=lambda j: -j[0][0])                      # long roads first
        jobs += [(k, name, s) for k in keys for name in ("ADB-full", "ADB-stopped", "ADB-green-positions", "ADB-red-positions", best[k],
                                                          "Unsignalized") for s in TEST]
        rows = []
        if (OUT / "episodes.csv").exists():                    # resume: keep finished episodes, run only the missing ones
            old = pd.read_csv(OUT / "episodes.csv")
            rows = old.to_dict("records")
            # max-pressure episodes are re-run if the tuned margin changed (e.g. after widening MARGINS)
            rows = [r for r in rows if r["policy"] != "MP" or int(r.get("mp_margin", -1)) == int(best[(int(r["n_cells"]), float(r["burst"]), float(r["level"]), int(r["all_red"]))].split("=")[1])]
            done = {(int(r["n_cells"]), float(r["burst"]), float(r["level"]), int(r["all_red"]), r["policy"], int(r["seed"])) for r in rows}
            jobs = [j for j in jobs if (*j[0], "MP" if j[1].startswith("MP m=") else j[1], j[2]) not in done]
            print(f"resuming: {len(rows)} stored episodes, {len(jobs)} to run", flush=True)
        for i, r in enumerate(pool.imap_unordered(episode, jobs, chunksize=1)):
            r = dict(r)
            rows.append(r)
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(jobs)} episodes, {time.time() - t0:.0f} s", flush=True)
    ep = pd.DataFrame(rows)
    ep["policy"] = ep.policy.where(~ep.policy.str.startswith("MP m="), "MP")
    ep = ep.sort_values(["n_cells", "burst", "level", "all_red", "policy", "seed"])
    ep.to_csv(OUT / "episodes.csv", index=False)
    s = summarize(ep, tune)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(s[["n_cells", "burst", "level", "lost_time_s", "pos_value_mpc_pct", "pos_value_adb_pct", "plan_value_pct",
             "adb_minus_mpc_full_pct", "flip_rate_keep", "flip_rate_switch", "monitors_ok_all"]].to_string(index=False))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
