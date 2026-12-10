"""Synthetic tests for the real-data replay machinery (no dataset or network needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("plotly")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from traffic_cps.policies import FixedTime  # noqa: E402
import real_data as rd  # noqa: E402
import replay as rp  # noqa: E402


def test_scale_arrivals_identity_and_total():
    rng = np.random.default_rng(1)
    arr = rng.poisson(0.2, size=(600, 2)).astype(float)
    assert np.array_equal(rd.scale_arrivals(arr, 1.0), arr)
    for s in (1.5, 2.0):
        out = rd.scale_arrivals(arr, s)
        assert np.all(out >= 0) and np.allclose(out, np.round(out))
        assert abs(out.sum(0)[0] - s * arr.sum(0)[0]) <= 1 and abs(out.sum(0)[1] - s * arr.sum(0)[1]) <= 1


def test_logged_arrivals_are_injected_exactly_and_mass_is_conserved():
    rng = np.random.default_rng(2)
    arr = rng.poisson(0.15, size=(300, 2)).astype(float)
    hist = np.zeros((60, 2))
    served = np.tile(np.repeat([0, -1, 1, -1], 10), 8)[:300]
    pol = FixedTime(22)
    for env, sched in ((rp._make_env(arr, hist, rp.ScheduleSignal(served)), True), (rp._make_env(arr, hist), False)):
        for _ in range(300):
            env.step(0 if sched else pol.act(env))   # step() itself raises if mass conservation/CFL break
        assert np.allclose(env.cumulative_arrivals, arr.sum(0))


def test_schedule_signal_follows_log_and_serves_only_logged_group():
    served = np.array([0, 0, -1, 1, 1, -1, 0])
    sig = rp.ScheduleSignal(served)
    got = [sig.step(0)[0] for _ in served]
    assert got == [0, 0, None, 1, 1, None, 0]


def test_policy_sees_only_past_arrivals():
    arr = np.zeros((200, 2)); arr[100:, 0] = 1.0            # a surge begins at t = 100
    env, pol = rp._make_env(arr, np.zeros((60, 2))), FixedTime(22)
    for _ in range(100):
        env.step(pol.act(env))
    assert env.demand_rate()[0] == 0.0                     # the surge has not been observed yet
    for _ in range(30):
        env.step(pol.act(env))
    assert 0.4 < env.demand_rate()[0] < 0.6                # 30 of the last 60 s were surge seconds
