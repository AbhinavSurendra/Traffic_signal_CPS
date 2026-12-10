"""Checks for the SUMO bridge. Skipped when SUMO (eclipse-sumo + traci) is not installed."""
import numpy as np
import pytest

pytest.importorskip("traci")
pytest.importorskip("sumo")

from traffic_cps.core import CTMIntersection, Phase, TrafficConfig  # noqa: E402
from traffic_cps.policies import FixedTime  # noqa: E402
from sumo_bridge.plant import SumoIntersection, tls_state  # noqa: E402

CFG = TrafficConfig()


def test_signal_strings_never_conflict():
    links = [0, 1]
    for ph in Phase:
        s = tls_state(ph, links)
        assert sum(c in "Gy" for c in s) <= 1, (ph, s)
    assert tls_state(Phase.A_GREEN, links) == "Gr"
    assert tls_state(Phase.B_YELLOW, links) == "ry"
    assert tls_state(Phase.CLEAR_TO_A, links) == "rr"


def test_same_arrivals_and_conservation(tmp_path):
    seed, profile, H = 2103, "wave", 120
    env = CTMIntersection(CFG)
    env.reset(seed=seed, profile=profile)
    pol = FixedTime(24)
    for _ in range(H):
        env.step(pol.act(env))
    r = SumoIntersection(tmp_path, CFG, label="t1").run(FixedTime(24), "Fixed-time", seed, profile, horizon=H,
                                                       keep_trace=True)
    assert r.arrivals == int(env.cumulative_arrivals.sum())         # identical Poisson draws
    assert 0 <= r.departures <= r.arrivals
    # the shell's density view never holds more vehicles than SUMO has on the road
    for row in r.trace:
        assert np.all(row["density"] <= CFG.jam_density + 1e-12)
        assert row["density"].sum() * CFG.dx <= len(row["positions"]) + 1e-9
    # the signal automaton's guarantees carry over: legal phase sequence only
    phases = [row["phase"] for row in r.trace]
    for a, b in zip(phases, phases[1:]):
        assert b in (a, (a + 1) % 6)
