"""Independent transition checks and adversarial tests of certificate semantics."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from traffic_cps.core import CTMIntersection, Phase, SignalController, TrafficConfig
from traffic_cps.formal import (FrozenNetwork, StateBox, exact_step, feedback_reach, legal_actions,
                                observation_box, outward, rational, savla_fixed_embedding,
                                service_bound, signal_graph, signal_step, validate_state)


def test_outward_rounding_and_invalid_domains():
    for value in (Fraction(1, 3), Fraction(-1, 3), Fraction(0)):
        assert outward(value, False) <= value <= outward(value, True)
        assert outward(value, True) - outward(value, False) <= Fraction(1, 1 << 40)
    with pytest.raises(ValueError):
        StateBox([2], [1])
    with pytest.raises(ValueError):
        StateBox([0], [float("nan")])
    with pytest.raises(ValueError):
        validate_state(StateBox([0] * 22, [1] * 22), TrafficConfig())
    with pytest.raises(ValueError):
        feedback_reach(StateBox([0] * 22, [0] * 22), StateBox([0, 0], [0, 0]),
                       (Phase.A_GREEN, 0), replace(TrafficConfig(), dt=0.5), 1)


def test_exhaustive_automaton_matches_implementation_and_service_is_tight():
    for cfg in (TrafficConfig(), TrafficConfig(green_min=2, green_max=5, yellow=1, all_red=1)):
        graph = signal_graph(cfg)
        for (phase, age), edges in graph.items():
            signal = SignalController(cfg, phase=phase, elapsed=age)
            assert legal_actions((phase, age), cfg) == tuple(np.flatnonzero(signal.legal_actions()))
            for action, destination, served, active in edges:
                actual = SignalController(cfg, phase=phase, elapsed=age)
                expected_served, expected_phase = actual.step(action)
                assert (actual.phase, actual.elapsed) == destination
                assert served == (-1 if expected_served is None else expected_served)
                assert active == expected_phase
        for approach in (0, 1):
            bound = service_bound(graph, approach)
            assert bound["max_intervals_without_service"] == cfg.green_max + 2 * (cfg.yellow + cfg.all_red)
            for row in bound["witness"]:
                assert signal_step((Phase(row["phase"]), row["age"]), row["action"], cfg)[1] != approach


def test_exact_ctm_and_observation_match_unmodified_environment():
    cfg = replace(TrafficConfig(), stochastic_arrivals=False)
    env = CTMIntersection(cfg)
    env.reset(demand=[0.2, 0.3], profile="constant", initial_density=np.full((2, 10), 0.06))
    env.source_queue[:] = [2, 4]
    initial = tuple(map(rational, [*env.density.flatten(), *env.source_queue]))
    signal = (Phase.A_GREEN, 0)
    rates = StateBox([0.2, 0.3], [0.2, 0.3])
    exact_observation = observation_box(StateBox(initial, initial), rates, signal, cfg)
    assert np.allclose(list(map(float, exact_observation.lo)), env.observation(), atol=1e-7)
    for _ in range(24):
        action = int(1 in legal_actions(signal, cfg) and signal[1] >= 8)
        signal, served, _ = signal_step(signal, action, cfg)
        initial, _ = exact_step(initial, rates.lo, served, cfg.saturation_rate, cfg)
        env.step(action)
        assert np.allclose(list(map(float, initial)), [*env.density.flatten(), *env.source_queue], atol=1e-12)


def test_relu_bounds_enclose_exact_values_and_ties_keep():
    network = FrozenNetwork([([[1, -2], [-1, 2]], [0, 0]), ([[1, 1], [-1, -1]], [0, 0])])
    box = StateBox([-1, 0], [2, 3])
    interval = network.bounds(box)
    for point in ((-1, 0), (2, 3), (0, 1)):
        value = network.bounds(StateBox(point, point), rounded=False)
        assert all(low <= exact <= high for low, exact, high in zip(interval.lo, value.lo, interval.hi))
    tied = FrozenNetwork([([[0, 0], [0, 0]], [0, 0])])
    assert tied.possible_actions(box, (0, 1)) == (0,)
    sentinel = FrozenNetwork([([[0, 0], [0, 0]], [-2e9, -2e9])])
    with pytest.raises(ValueError, match="sentinel"):
        sentinel.possible_actions(box, (1,))


def test_feedback_union_and_budget_are_not_false_certificates():
    cfg = TrafficConfig(n_cells=1, stochastic_arrivals=False)
    initial = StateBox([0, 0, 0, 0], [0.01, 0.01, 1, 1])
    rates = StateBox([0, 0], [0.1, 0.1])
    result = feedback_reach(initial, rates, (Phase.A_GREEN, 8), cfg, 8)
    assert result["status"] == "proved"
    assert max(row["boxes"] for row in result["history"]) > 1
    budget = feedback_reach(initial, rates, (Phase.A_GREEN, 8), cfg, 8, max_boxes=1)
    assert budget["status"] == "inconclusive" and budget["reason"] == "box_budget"
    wide = StateBox([0, 0, 0, 0], [0.15, 0.15, 45, 45])
    assert feedback_reach(wide, rates, (Phase.A_GREEN, 8), cfg, 2)["status"] == "inconclusive"


def test_all_legal_reach_contains_every_small_schedule():
    cfg = TrafficConfig(n_cells=1)
    point = (Fraction(1, 20), Fraction(1, 30), Fraction(1), Fraction(2))
    initial = StateBox(point, point)
    rates = StateBox([0.1, 0.2], [0.1, 0.2])
    result = feedback_reach(initial, rates, (Phase.A_GREEN, 8), cfg, 12)
    frontier = [((Phase.A_GREEN, 8), point)]
    for row in result["history"][1:]:
        next_frontier = []
        for signal, state in frontier:
            for action in legal_actions(signal, cfg):
                destination, served, _ = signal_step(signal, action, cfg)
                next_state, _ = exact_step(state, rates.lo, served, cfg.saturation_rate, cfg)
                assert all(rational(low) <= value <= rational(high)
                           for low, value, high in zip(row["lo"], next_state, row["hi"]))
                next_frontier.append((destination, next_state))
        frontier = next_frontier


def test_savla_specialization_diagonal_and_nonmonotonicity():
    low, high = (Fraction(5), Fraction(0)), (Fraction(51, 10), Fraction(0))
    assert savla_fixed_embedding(low, low)[1] > savla_fixed_embedding(high, high)[1]
    enclosure_low, enclosure_high = savla_fixed_embedding(low, high), savla_fixed_embedding(high, low)
    for point in (low, high, (Fraction(101, 20), Fraction(0))):
        actual = savla_fixed_embedding(point, point)
        assert all(left <= value <= right for left, value, right in zip(enclosure_low, actual, enclosure_high))


def test_smt_obligations_and_deliberately_false_property(tmp_path):
    z3 = pytest.importorskip("z3")
    from traffic_cps.formal_smt import check_obligation, ctm_obligations, savla_obligations
    assert all(row["status"] == "proved" for row in ctm_obligations(TrafficConfig(n_cells=2), tmp_path))
    checks = savla_obligations(tmp_path)
    assert [row["status"] for row in checks] == ["proved"] * 4 + ["refuted"]
    value = z3.Real("value")
    assert check_obligation("false", [value >= 0], value > 1, tmp_path)["status"] == "refuted"
    assert (tmp_path / "ctm_mass.smt2").is_file()


def test_correlated_gap_and_symbolic_frozen_network(tmp_path):
    pytest.importorskip("z3")
    from traffic_cps.formal_smt import network_action_obligations
    network = FrozenNetwork([([[1, 1], [1, 1]], [0, 1])])
    box = StateBox([-10, -10], [10, 10])
    assert network.possible_actions(box, (0, 1)) == (1,)
    results = network_action_obligations(network, box, "synthetic", tmp_path)
    assert [row["status"] for row in results] == ["refuted", "proved"]
    correlated = FrozenNetwork([([[1], [1]], [0, 0]), ([[1, 0], [0, 1]], [0, 1])])
    region = StateBox([-10], [10])
    assert correlated.possible_actions(region, (0, 1)) == (0, 1)
    assert network_action_obligations(correlated, region, "correlated", tmp_path)[1]["status"] == "proved"
    assert correlated.possible_actions(region, (0, 1)) == (1,)
    assert StateBox([-11], [10]) not in correlated._action_certificates


def test_frozen_checkpoint_interval_matches_torch_on_prespecified_corners():
    from scripts.formal_verification import ROOT, load_frozen, panel
    cfg, network, policy = load_frozen(ROOT / "outputs/final/dqn.pt")
    for case in panel(cfg):
        interval = observation_box(case["initial"], case["rates"], case["signal"], cfg)
        output = network.bounds(interval)
        gap = network.bounds(interval, action_gap=True)
        for point in (interval.lo, interval.hi):
            exact = network.bounds(StateBox(point, point), rounded=False)
            assert all(left <= value <= right for left, value, right in zip(output.lo, exact.lo, output.hi))
            assert gap.lo[0] <= exact.lo[1] - exact.lo[0] <= gap.hi[0]
        assert not policy.net.training
