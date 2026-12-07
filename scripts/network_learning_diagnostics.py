"""Evaluate the factorial and frozen policies on matched physical counterfactuals.

Run from the checkout with PYTHONPATH including the root:
    python scripts/network_learning_diagnostics.py --runs DIR --output DIR
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from network_counterfactual import matched_state, reference
from traffic_cps.arrival_rule import ArrivalCurveRule
from traffic_cps.network import A1, A2, B1, SINKS, Corridor
from traffic_cps.network_learning import observation, step_cost
from traffic_cps.planner import schedule_actions
from traffic_cps.rl import QNet
from scripts.network_learning_study import FACTORS, FIXED, GAMMA, ROOT, frozen_policy, scenario
from scripts.network_theory_study import plans, run_case

SEEDS = (513, 514, 515)
HORIZON = 40
EPS = 1e-8
ARCHIVE = ROOT / "outputs/investigation"
PARTIAL = {(1, 12), (2, 11), (4, 8)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def policies(runs):
    for seed in SEEDS:
        folder = runs / str(seed)
        meta = json.loads((folder / "run.json").read_text())
        for mode, objective in FACTORS:
            label = f"{mode}_{objective}"
            path = folder / f"{label}.pt"
            assert digest(path.read_bytes()) == meta["trained"][label]["file_sha256"]
            saved = torch.load(path, map_location="cpu", weights_only=False)
            assert (saved["observation_mode"], saved["objective"], saved["seed"]) == (mode, objective, seed)
            net = QNet(saved["obs_dim"])
            net.load_state_dict(saved["state_dict"])
            yield label, seed, net.eval(), mode, False
    checkpoints = json.loads((ARCHIVE / "network_theory/remote_verification/audit_summary.json").read_text())["checkpoints"]
    for name, saved in checkpoints.items():
        loaded, rates = frozen_policy(ROOT / saved["path"])
        yield name, -1, loaded.net, None, rates


def dry_state(a, b, tau, offset, supply="open"):
    env = matched_state(a, b, tau, supply if supply in ("jam", "congested") else "open")
    env.signals = (env.signals[0], Corridor(env.cfg, offset=offset).signals[1])
    if supply in ("front", "rear"):
        env.density[A2, [0, -1]] = [.135, .015] if supply == "front" else [.015, .135]
    return env


def visited():
    """Prespecified baseline-visited legal A-green states, chosen by inlet supply."""
    for case in range(9):
        rates, offset, arrivals = scenario(7101, case, 600, test=True)
        env = Corridor(rates=rates, offset=offset)
        candidates = []
        for step, arrivals_t in enumerate(arrivals):
            signal = env.signals[0]
            if step >= 100 and signal.green_approach == 0 and signal.legal_actions().all():
                feature = observation(env)[32]
                candidates.append((float(feature), step, copy.deepcopy(env)))
            env.step([FIXED.act(env.view(0)), FIXED.act(env.view(1))], arrivals_t)
        highest = max(candidates, key=lambda x: (x[0], -x[1]))
        feasible = [x for x in candidates if x[1] != highest[1]]
        low = min(feasible, key=lambda x: (x[0], x[1]))
        for label, row in (("highest", highest), ("lowest_other", low)):
            yield f"visited_{case}_{label}", row[2], dict(panel="visited", group=case,
                                                       stream=case, step=row[1], supply=label)

    # Dedicated held-out overload trajectories supply endogenous receiving
    # restrictions if ordinary symmetric test streams leave A2 unblocked.
    stress = ArrivalCurveRule()
    rates = (.42, .05, .08)
    for case, offset in enumerate((0, 17, 43)):
        rng = np.random.default_rng([7102, case, 20261207])
        arrivals = rng.poisson(rates, size=(650, 3))
        env = Corridor(rates=rates, offset=offset)
        found = set()
        for t, arrivals_t in enumerate(arrivals):
            signal = env.signals[0]
            if signal.green_approach == 0 and signal.legal_actions().all():
                fraction = observation(env)[32]
                label = "open" if fraction == 1. else "restricted" if t >= 100 and fraction < .70 else None
                if label is not None and label not in found:
                    found.add(label)
                    yield f"stress_{case}_{label}", copy.deepcopy(env), dict(
                        panel="visited_stress", group=case, stream=case, step=t, supply=label)
                    if len(found) == 2:
                        break
            env.step([stress.act(env.view(0)), FIXED.act(env.view(1))], arrivals_t)
        assert found == {"open", "restricted"}, (case, found)


def cases():
    phase = pd.read_csv(ARCHIVE / "network_theory/remote_verification/boundary_cases.csv")
    for row in phase.itertuples():
        yield (f"phase_{row.tau}_{row.downstream_age}", dry_state(row.a, row.b, row.tau, row.downstream_age),
               dict(panel="phase", group=row.tau, a=row.a, b=row.b, tau=row.tau,
                    offset=row.downstream_age, archived_gap=row.optimal_ctm_gap,
                    queue_gap=row.optimal_queue_gap, continuous_gap=row.continuous_gap,
                    paired_ctm_gap=row.paired_ctm_gap, partial=(row.tau, row.downstream_age) in PARTIAL))
    for offset in (0, 18):
        theo = run_case(2., 4., 3, offset)
        yield (f"anchor_{offset}", dry_state(2., 4., 3, offset),
               dict(panel="phase_anchor", group=3, a=2., b=4., tau=3, offset=offset,
                    queue_gap=theo["optimal_queue_gap"], continuous_gap=theo["continuous_gap"],
                    paired_ctm_gap=theo["paired_ctm_gap"]))
    supply = pd.read_csv(ARCHIVE / "network_transfer/counterfactuals/counterfactuals.csv")
    for row in supply.query("panel == 'supply' and horizon == 40 and dx_m == 15 and not joint").itertuples():
        yield (f"supply_{row.a}_{row.b}_{row.supply}", dry_state(row.a, row.b, row.tau, 0, row.supply),
               dict(panel="supply", group=f"{row.a}_{row.b}", a=row.a, b=row.b, tau=row.tau,
                    offset=0, supply=row.supply, archived_gap=row.network_gap))
    for a, b in ((1.5, 3.5), (2.5, 3.)):
        for tau in (1, 3, 5):
            for offset in (2, 10, 19, 44, 48):
                theo = run_case(a, b, tau, offset)
                yield (f"new_phase_{a}_{b}_{tau}_{offset}", dry_state(a, b, tau, offset),
                       dict(panel="new_phase", group=f"{a}_{b}_{tau}", a=a, b=b, tau=tau, offset=offset,
                            queue_gap=theo["optimal_queue_gap"], continuous_gap=theo["continuous_gap"],
                            paired_ctm_gap=theo["paired_ctm_gap"]))
        for tau in (0, 1):
            for supply in ("front", "rear"):
                yield (f"new_supply_{a}_{b}_{tau}_{supply}", dry_state(a, b, tau, 10, supply),
                       dict(panel="new_supply", group=f"{a}_{b}_{tau}", a=a, b=b, tau=tau,
                            offset=10, supply=supply))
    yield from visited()


@torch.no_grad()
def response(policy, env):
    _, _, net, mode, rates = policy
    obs = (env.view(0, observe_rates=rates).observation() if mode is None
           else observation(env, mode=mode))
    q = net(torch.as_tensor(obs)).numpy()
    legal = env.signals[0].legal_actions()
    return q, int(np.argmax(np.where(legal, q, -np.inf))), digest(obs.tobytes())


def trace(env, policy=None, first=None, plan=None):
    env = copy.deepcopy(env)
    rows = []
    for t in range(HORIZON):
        if plan is not None:
            action = plan[t]
        elif t == 0 and first is not None:
            action = first
        else:
            _, action, _ = response(policy, env)
        info = env.step([action, FIXED.act(env.view(1))], env.rates)
        rows.append(dict(t=t, request=action, j1_served=info["served"][0],
                         j2_served=info["served"][1], reached_a2=info["flux"][A1, -1],
                         exited_a2=info["flux"][A2, -1], exited_b1=info["flux"][B1, -1],
                         total_exits=info["flux"][SINKS, -1].sum(), receiving=info["receiving"],
                         network=step_cost(info), local=step_cost(info, objective="local")))
    return rows


def trace_summary(rows, offset):
    exit_steps = [r["t"] for r in rows if r["exited_a2"] > EPS]
    before_close = [r for r in rows if r["t"] < 24 - offset]
    return dict(network_cost=sum(r["network"] for r in rows),
                discounted_network=sum(GAMMA**r["t"] * r["network"] for r in rows),
                discounted_local=sum(GAMMA**r["t"] * r["local"] for r in rows),
                switch_requests=" ".join(str(r["t"]) for r in rows if r["request"]),
                a2_first_exit=min(exit_steps, default=-1),
                a2_exit_current_window=sum(r["exited_a2"] for r in before_close),
                internal_before_first_switch=sum(r["reached_a2"]
                    for r in rows[:next((r["t"] for r in rows if r["request"]), HORIZON)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    models = list(policies(args.runs))
    states, responses, time_series, trajectories = [], [], [], []
    for key, env, metadata in cases():
        values, winners, _ = reference(env, horizon=HORIZON)
        gap = values["network_gap"]
        for field in ("archived_gap", "queue_gap"):
            if field in metadata:
                np.testing.assert_allclose(gap, metadata[field], atol=EPS, rtol=0)
        assert env.signals[0].legal_actions().all()
        states.append(dict(case=key, **metadata, **values, j1_age=env.signals[0].elapsed,
                           j2_phase=int(env.signals[1].phase), j2_age=env.signals[1].elapsed,
                           receiving=observation(env)[32], storage=observation(env)[33],
                           forecast_rates=json.dumps(env.rates.tolist()),
                           state_density=json.dumps(env.density.tolist()),
                           source=json.dumps(env.source_queue.tolist())))
        replay = metadata.get("partial", False) or key in ("anchor_0", "anchor_18",
                                                             "supply_4_4_open", "supply_4_4_jam")
        for policy in models:
            label, seed = policy[:2]
            q, action, obs_hash = response(policy, env)
            wrong = (action == 1 and gap > EPS) or (action == 0 and gap < -EPS)
            responses.append(dict(case=key, policy=label, seed=seed, action=action, q_keep=q[0],
                                  q_switch=q[1], reward_gap=float(q[1]-q[0]), input_sha256=obs_hash,
                                  regret=abs(gap) if wrong else 0., strict_error=int(wrong)))
            if replay:
                for first in (0, 1):
                    series = trace(env, policy=policy, first=first)
                    identity = dict(case=key, policy=label, seed=seed, first=first)
                    trajectories.append(dict(**identity, greedy_first=action,
                                             **trace_summary(series, metadata["offset"])))
                    time_series.extend(dict(**identity, **row) for row in series)
        if replay:
            departure_counts = []
            for first, winner in enumerate(winners):
                series = trace(env, plan=schedule_actions(winner[:, 0]))
                identity = dict(case=key, policy="optimal_ctm", seed=-1, first=first)
                summary = trace_summary(series, metadata["offset"])
                np.testing.assert_allclose(summary["network_cost"],
                    values["network_switch" if first else "network_keep"], atol=EPS, rtol=0)
                trajectories.append(dict(**identity, greedy_first=int(gap < -EPS), **summary))
                time_series.extend(dict(**identity, **row) for row in series)
                departure_counts.append(np.cumsum([0.] + [row["total_exits"] for row in series[:-1]]))
            np.testing.assert_allclose((departure_counts[0] - departure_counts[1]).sum(), gap,
                                       atol=EPS, rtol=0)
        if metadata.get("partial", False):
            pair = plans(env.cfg, metadata["a"], metadata["b"], metadata["tau"], HORIZON)
            summaries = []
            for first, plan in enumerate(pair):
                series = trace(env, plan=schedule_actions(plan))
                identity = dict(case=key, policy="two_plan_ctm", seed=-1, first=first)
                summary = trace_summary(series, metadata["offset"])
                summaries.append(summary)
                trajectories.append(dict(**identity, greedy_first=int(metadata["paired_ctm_gap"] < -EPS), **summary))
                time_series.extend(dict(**identity, **row) for row in series)
            np.testing.assert_allclose(summaries[1]["network_cost"] - summaries[0]["network_cost"],
                                       metadata["paired_ctm_gap"], atol=EPS, rtol=0)
    frame = pd.DataFrame(states)
    predictions = pd.DataFrame(responses).merge(
        frame[["case", "network_gap", "local_opt_gap", "panel", "group"]], on="case")
    fixed_inputs = predictions.query("not panel.str.startswith('visited') and "
                                     "(seed == -1 or policy in ['local_global','local_local'])")
    groups = fixed_inputs.groupby(["policy", "seed", "panel", "group"])
    assert (groups[["input_sha256", "reward_gap", "action"]].nunique() == 1).all().all()
    for name, table in (("states", frame), ("responses", predictions),
                        ("continuations", pd.DataFrame(trajectories)), ("trajectories", pd.DataFrame(time_series))):
        table.to_csv(args.output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
