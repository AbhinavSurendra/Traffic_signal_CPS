"""Cross-check the committed controllers in SUMO, a microscopic simulator.

Runs Fixed-time (24 s), Max-pressure (margin 8) and the committed Double-DQN on the 24
held-out test episodes (seeds 2101-2112, variable and wave demand) twice: in the group's
CTM and in SUMO, with identical arrival counts per seed. Nothing is retrained; no file
outside outputs/sumo_crosscheck/ is written.

    python scripts/sumo_crosscheck.py            # ~2 minutes, needs: pip install eclipse-sumo traci
    python scripts/sumo_crosscheck.py --gui --seed 2101 --policy dqn   # watch one episode in sumo-gui
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from traffic_cps.core import CTMIntersection, TrafficConfig  # noqa: E402
from traffic_cps.policies import FixedTime, MaxPressure  # noqa: E402
from traffic_cps.rl import load_dqn  # noqa: E402
from sumo_bridge.plant import SumoIntersection  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from paired_bootstrap import summarize as paired_bootstrap  # noqa: E402  (the group's own procedure)

CFG_JSON = json.loads((ROOT / "outputs/final/experiment_config.json").read_text())
CFG = TrafficConfig(**CFG_JSON["traffic_config"])
FIXED_G = int(CFG_JSON["selected_fixed_baseline"].split("=")[-1])
MP_M = float(CFG_JSON["selected_pressure_baseline"].split("=")[-1])
SEEDS = list(range(2101, 2113))
PROFILES = ["variable", "wave"]
OUT = ROOT / "outputs/sumo_crosscheck"


def policies():
    return {"Fixed-time": lambda: FixedTime(FIXED_G),
            "Max-pressure": lambda: MaxPressure(MP_M),
            "Double-DQN": lambda: load_dqn(ROOT / "outputs/final/dqn.pt", CFG)}


def run_ctm(policy, seed, profile):
    env = CTMIntersection(CFG)
    env.reset(seed=seed, profile=profile)
    switches = 0
    for _ in range(CFG.horizon):
        a = policy.act(env)
        switches += a
        env.step(a)
    return env.total_vehicle_seconds, switches


def summarize(df: pd.DataFrame) -> dict:
    """Mean cost per simulator and paired DQN-vs-baseline differences.

    Intervals come from the group's scripts/paired_bootstrap.py (10,000 resamples, seed 513),
    so the SUMO column is computed exactly as the report's Table 1 is.
    """
    summary = {"episodes": int(df.groupby(["seed", "profile"]).ngroups), "seeds": sorted(df.seed.unique().tolist()),
               "profiles": sorted(df.profile.unique().tolist()),
               "max_abs_ctm_vs_committed": float((df.ctm_vehicle_seconds - df.committed_ctm_vehicle_seconds).abs().max()),
               "bootstrap": "scripts/paired_bootstrap.py: paired percentile, 10000 resamples, seed 513",
               "mean_vehicle_seconds": {}, "dqn_minus_baseline": {}}
    for sim_ in ("ctm", "sumo"):
        m = df.rename(columns={f"{sim_}_vehicle_seconds": "total_vehicle_seconds"})
        summary["mean_vehicle_seconds"][sim_] = {k: round(float(v), 1) for k, v in
                                                 m.groupby("policy").total_vehicle_seconds.mean().items()}
        for base, r in paired_bootstrap(m[["policy", "seed", "profile", "total_vehicle_seconds"]]).items():
            summary["dqn_minus_baseline"][f"{sim_}: DQN - {base}"] = dict(
                mean=round(r["mean_difference_vehsec"], 1),
                ci95=[round(r["bootstrap_ci_low"], 1), round(r["bootstrap_ci_high"], 1)],
                percent=round(-r["percent_improvement"], 1), dqn_better_episodes=r["wins"])
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui", action="store_true", help="watch one episode in sumo-gui")
    ap.add_argument("--seed", type=int, default=2101)
    ap.add_argument("--profile", default="variable")
    ap.add_argument("--policy", default="dqn", choices=["fixed", "pressure", "dqn"])
    args = ap.parse_args()
    pols = policies()
    if args.gui:
        name = {"fixed": "Fixed-time", "pressure": "Max-pressure", "dqn": "Double-DQN"}[args.policy]
        sim = SumoIntersection(OUT / "net_gui", CFG, gui=True, label="gui")
        r = sim.run(pols[name](), name, args.seed, args.profile)
        print(f"{name} seed {args.seed} {args.profile}: {r.vehicle_seconds:.0f} vehicle-seconds in SUMO")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    committed = pd.read_csv(ROOT / "outputs/final/episode_metrics.csv")
    sim = SumoIntersection(OUT / "net", CFG)
    rows = []
    for name, make in pols.items():
        for profile in PROFILES:
            for seed in SEEDS:
                ctm_vs, ctm_sw = run_ctm(make(), seed, profile)
                ref = committed[(committed.policy == name) & (committed.seed == seed) & (committed.profile == profile)]
                r = sim.run(make(), name, seed, profile)
                rows.append(dict(policy=name, seed=seed, profile=profile,
                                 ctm_vehicle_seconds=ctm_vs, committed_ctm_vehicle_seconds=float(ref.total_vehicle_seconds.iloc[0]),
                                 ctm_switches=ctm_sw, sumo_vehicle_seconds=r.vehicle_seconds, sumo_switches=r.switches,
                                 arrivals=r.arrivals, sumo_departures=r.departures, sumo_max_entry_queue=r.max_entry_queue))
                print(f"{name:12s} {profile:8s} {seed}: CTM {ctm_vs:7.0f}  SUMO {r.vehicle_seconds:7.0f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "episodes.csv", index=False)

    summary = summarize(df)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
