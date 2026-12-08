"""Run the bounded local formal study without training or remote access."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from fractions import Fraction
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from traffic_cps.core import CTMIntersection, Phase, TrafficConfig
from traffic_cps.formal import (FrozenNetwork, StateBox, exact_step, feedback_reach, legal_actions,
                                observation_box, rational, savla_fixed_embedding, service_bound,
                                signal_graph, signal_step)
from traffic_cps.formal_smt import ctm_obligations, network_action_obligations, savla_obligations
from traffic_cps.rl import DQNPolicy, QNet


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_hashes():
    hashes = {}
    for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        if name.startswith("outputs/final/"):
            actual = sha256(ROOT / name)
            if actual != expected:
                raise ValueError(f"Original snapshot changed: {name}")
            hashes[name] = actual
    if len(hashes) != 14:
        raise ValueError("Expected the fourteen preserved snapshot files")
    return hashes


def load_frozen(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = replace(TrafficConfig(**checkpoint["config"]), stochastic_arrivals=False)
    if checkpoint["obs_dim"] != 2 * cfg.n_cells + 11:
        raise ValueError("Checkpoint observation metadata does not match its physical configuration")
    model = QNet(checkpoint["obs_dim"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    layers = [(module.weight.detach().cpu().tolist(), module.bias.detach().cpu().tolist())
              for module in model.net if isinstance(module, torch.nn.Linear)]
    return cfg, FrozenNetwork(layers), DQNPolicy(model)


def panel(cfg):
    count = 2 * cfg.n_cells
    definitions = [
        ("light_box", "0", "0.005", "0", "1", "0.08", "0.12"),
        ("near_storage_box", "0.025", "0.035", "43", "44.5", "0.2", "0.3"),
        ("congested_box", "0.12", "0.15", "40", "42", "0.1", "0.2"),
    ]
    return [{"name": name, "initial": StateBox([rho_low] * count + [queue_low] * 2,
                                                [rho_high] * count + [queue_high] * 2),
             "rates": StateBox([rate_low] * 2, [rate_high] * 2), "horizon": 16,
             "signal": (Phase.A_GREEN, 8)}
            for name, rho_low, rho_high, queue_low, queue_high, rate_low, rate_high in definitions]


def replay_corner(case, cfg, network, policy):
    state = case["initial"].hi
    rates = case["rates"].hi
    signal = case["signal"]
    env = CTMIntersection(cfg)
    env.reset(demand=list(map(float, rates)), profile="constant",
              initial_density=np.array(list(map(float, state[:-2]))).reshape(2, cfg.n_cells))
    env.source_queue[:] = list(map(float, state[-2:]))
    env.signal.phase, env.signal.elapsed = signal
    trace = [{"step": 0, "state": list(map(str, state)), "float_queues": env.source_queue.tolist()}]
    agrees = True
    maximum_error = 0.0
    for time in range(case["horizon"]):
        observation = observation_box(StateBox(state, state), StateBox(rates, rates), signal, cfg)
        logits = network.bounds(observation, rounded=False).lo
        legal = legal_actions(signal, cfg)
        masked = tuple(logits[action] if action in legal else Fraction(-10**9) for action in range(2))
        action = int(masked[1] > masked[0])
        if action not in legal:
            raise ValueError("The actual finite-sentinel policy selected an illegal action")
        float_action = policy.act(env)
        agrees &= action == float_action
        destination, served, _ = signal_step(signal, action, cfg)
        state, _ = exact_step(state, rates, served, cfg.saturation_rate, cfg)
        _, _, _, info = env.step(float_action)
        discrepancy = np.max(np.abs(np.array(list(map(float, state))) - np.r_[env.density.flatten(), env.source_queue]))
        maximum_error = max(maximum_error, float(discrepancy))
        trace.append({"step": time + 1, "action": action, "float_action": float_action,
                      "phase_before": int(signal[0]), "age_before": signal[1],
                      "state": list(map(str, state)), "float_queues": env.source_queue.tolist(),
                      "float_mass_residual": info["mass_error"]})
        signal = destination
    exact_maximum = max(rational(value) for row in trace for value in row["state"][-2:])
    return {"initial_corner": "upper", "arrival_sequence": "constant upper bound", "trace": trace,
            "violates_queue_spec": exact_maximum > rational(cfg.boundary_queue_limit),
            "maximum_queue": str(exact_maximum), "float_actions_agree": bool(agrees),
            "float_state_max_error": maximum_error}


def run(destination):
    original = snapshot_hashes()
    torch.set_num_threads(1)
    cfg, network, policy = load_frozen(ROOT / "outputs/final/dqn.pt")
    destination.mkdir(parents=True, exist_ok=False)
    results = {"scope": "exact-real isolated CTM and frozen DQN; not an IEEE-754, PDE or training guarantee",
               "execution": "local only; no CARC, training or checkpoint modification",
               "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
               "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "python": platform.python_version(), "packages": {name: version(name) for name in ("numpy", "torch", "z3-solver")},
               "checkpoint_sha256": sha256(ROOT / "outputs/final/dqn.pt"), "config": asdict(cfg),
               "arithmetic": "decimal configuration rationals; exact binary32 stored weights; outward 2^-40 interval rounding"}
    print("Checking inductive CTM and Li-Savla obligations", flush=True)
    results["smt"] = ctm_obligations(cfg, destination / "smt") + savla_obligations(destination / "smt")
    graph = signal_graph(cfg)
    results["automaton"] = {"reachable_states": len(graph), "edges": sum(map(len, graph.values())),
                            "service": [service_bound(graph, approach) for approach in (0, 1)]}
    results["savla_example"] = {"lower_initial": ["5", "0"], "upper_initial": ["51/10", "0"],
                                "lower_plant": list(map(str, savla_fixed_embedding((Fraction(5), Fraction(0)), (Fraction(5), Fraction(0))))),
                                "upper_plant": list(map(str, savla_fixed_embedding((Fraction(51, 10), Fraction(0)), (Fraction(51, 10), Fraction(0)))))}
    results["cases"] = []
    for case in panel(cfg):
        print(f"Checking {case['name']}", flush=True)
        action_checks = network_action_obligations(network, observation_box(case["initial"], case["rates"], case["signal"], cfg),
                                                   case["name"], destination / "smt")
        certificate = feedback_reach(case["initial"], case["rates"], case["signal"], cfg, case["horizon"], network)
        unrestricted = feedback_reach(case["initial"], case["rates"], case["signal"], cfg, case["horizon"])
        replay = replay_corner(case, cfg, network, policy)
        outcome = "refuted" if replay["violates_queue_spec"] else certificate["status"]
        record = {"name": case["name"], "horizon_steps": case["horizon"], "initial_phase": int(case["signal"][0]),
                  "initial_age": case["signal"][1], "initial_box": {"lo": list(map(str, case["initial"].lo)), "hi": list(map(str, case["initial"].hi))},
                  "rate_box": {"lo": list(map(str, case["rates"].lo)), "hi": list(map(str, case["rates"].hi))},
                  "status": outcome, "dqn_reachability": certificate, "all_legal_reachability": unrestricted,
                  "initial_action_smt": action_checks, "corner_replay": replay}
        if certificate["status"] == "proved" and replay["violates_queue_spec"]:
            raise RuntimeError("Certificate failed independent concrete replay")
        results["cases"].append(record)
        print(f"  {outcome}; actions pruned={certificate['pruned_actions']}", flush=True)
    first = panel(cfg)[0]
    budget = feedback_reach(first["initial"], first["rates"], first["signal"], cfg, 4, max_boxes=1)
    results["budget_negative_control"] = {"status": budget["status"], "reason": budget["reason"]}
    results["snapshot_sha256"] = snapshot_hashes()
    if results["snapshot_sha256"] != original:
        raise RuntimeError("Snapshot changed while verifying")
    files = ("traffic_cps/core.py", "traffic_cps/rl.py", "traffic_cps/formal.py", "traffic_cps/formal_smt.py",
             "scripts/formal_verification.py", "tests/test_formal.py", "requirements-formal.txt")
    results["source_sha256"] = {name: sha256(ROOT / name) for name in files}
    results["smt_sha256"] = {path.relative_to(destination).as_posix(): sha256(path)
                             for path in sorted((destination / "smt").glob("*.smt2"))}
    (destination / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Evidence: {destination / 'results.json'}", flush=True)
    expected = ["proved"] * 7 + ["refuted"]
    return 0 if [row["status"] for row in results["smt"]] == expected else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/formal-verification")
    args = parser.parse_args(argv)
    destination = args.output.resolve()
    protected = [ROOT / "outputs/final", ROOT / "report"]
    if any(destination.is_relative_to(path.resolve()) for path in protected):
        parser.error("Do not write verification outputs into original snapshots or the manuscript")
    return run(destination)


if __name__ == "__main__":
    raise SystemExit(main())
