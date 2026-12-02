"""Tests for the Dec 2026 fixes and the exact CTM planner."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from traffic_cps.bellman import BellmanSwitch, ReducedConfig
from traffic_cps.core import CTMIntersection, TrafficConfig
from traffic_cps.planner import CTMPlanner, _patterns, queue_view, schedule_actions, simulate

ROOT = Path(__file__).resolve().parents[1]


# ---------- reduced Bellman model -------------------------------------------------
def test_reduced_bellman_exact_queues_accumulate_arrivals():
    b = BellmanSwitch(ReducedConfig(), horizon=6)
    q, phase, age = np.array([0., 0.]), 0, 8
    for _ in range(5):
        _, qp, phase, age = b.one_step(q, phase, age, 0)
        q = b.quantize(qp)
    assert q[1] == pytest.approx(5 * 0.25 * 2.0)   # red queue grows by lam_b dt per step


def test_reduced_bellman_original_rounding_is_reproducible_and_documented():
    stored = pd.read_csv(ROOT / "outputs/final/03_bellman_delta.csv", index_col=0).to_numpy()
    b = BellmanSwitch(ReducedConfig(bin_width=1.0), horizon=11)
    qgrid = np.arange(0, 19, 2)
    d = np.array([[b.delta(float(qa), float(qb), phase=0, age=8) for qa in qgrid] for qb in qgrid])
    assert np.allclose(d, stored)
    # with whole-vehicle bins a red queue at an even count never grows (the bug)
    q, phase, age = np.array([0., 2.]), 0, 8
    for _ in range(5):
        _, qp, phase, age = b.one_step(q, phase, age, 0)
        q = b.quantize(qp)
    assert q[1] == 2.0


def test_reduced_bellman_matches_brute_force():
    cfg = ReducedConfig()
    b = BellmanSwitch(cfg, horizon=7)

    def brute(q, phase, age, h):
        if h == 0:
            return 0.
        allowed = (0, 1) if cfg.green_min <= age < cfg.green_max and phase < 2 else (1,) if age >= cfg.green_max and phase < 2 else (0,)
        best = np.inf
        for a in allowed:
            c, qp, p2, a2 = b.one_step(q, phase, age, a)
            best = min(best, c + brute(qp, p2, a2, h - 1))
        return best

    for qa, qb in [(0., 0.), (3., 7.), (6.5, 1.25)]:
        vals = []
        for a in (0, 1):
            c, qp, p2, a2 = b.one_step(np.array([qa, qb]), 0, 8, a)
            vals.append(c + brute(qp, p2, a2, 6))
        assert b.delta(qa, qb, phase=0, age=8) == pytest.approx(vals[1] - vals[0], abs=1e-6)


# ---------- repository hygiene and information ablation ----------------------------
def test_stress_test_does_not_touch_snapshot(tmp_path):
    import stress_test
    before = (ROOT / "outputs/final/stress_results.csv").read_bytes()
    out = stress_test.main(["--output", str(tmp_path / "s.csv")])
    assert (ROOT / "outputs/final/stress_results.csv").read_bytes() == before
    new, ref = pd.read_csv(out), pd.read_csv(ROOT / "outputs/final/stress_results.csv")
    assert np.allclose(new.select_dtypes("number"), ref.select_dtypes("number"))


def test_observe_rates_switch():
    on = CTMIntersection(TrafficConfig()); on.reset(seed=5)
    off = CTMIntersection(TrafficConfig(observe_rates=False)); off.reset(seed=5)
    n = 2 * on.cfg.n_cells + 2
    assert np.all(on.observation()[n:n + 2] > 0)
    assert np.all(off.observation()[n:n + 2] == 0)
    assert off.observation().shape == on.observation().shape


# ---------- exact CTM planner ------------------------------------------------------
def _env(seed=3, profile="variable", n_cells=10):
    cfg = TrafficConfig(stochastic_arrivals=False, n_cells=n_cells)
    env = CTMIntersection(cfg)
    env.reset(seed=seed, profile=profile)
    rng = np.random.default_rng(seed)
    env.density[...] = rng.uniform(0, cfg.jam_density, size=env.density.shape)
    env.source_queue[...] = rng.uniform(0, 4, size=2)
    for _ in range(9):                       # reach a decision state (A green, elapsed 9)
        env.step(0)
    return env


def test_planner_simulation_replicates_environment():
    env = _env()
    H = 45
    pats = _patterns(env.signal.elapsed, H, 8, 40, 5, 1)
    rng = np.random.default_rng(0)
    lam = np.array([env.demand_rate(env.t + k) for k in range(H)])
    for idx in rng.choice(len(pats), 25, replace=False):
        served = np.where(pats[idx] < 0, -1, np.where(pats[idx] == 0, 0, 1))[None, :]
        c = simulate(env.density, env.source_queue, served, lam, env.cfg)[0]
        e2 = env.clone(); start = e2.total_vehicle_seconds
        for a in schedule_actions(pats[idx]):
            e2.step(a)
        assert c == pytest.approx(e2.total_vehicle_seconds - start, rel=1e-12, abs=1e-9)


def test_planner_first_action_values_match_exhaustive_search():
    env = _env(seed=11)
    H = 22
    planner = CTMPlanner(horizon=H, forecast="profile")
    qk, qs = planner.q_values(env)

    def search(e, h):
        if h == 0:
            return 0.
        best = np.inf
        for a in np.flatnonzero(e.signal.legal_actions()):
            e2 = e.clone(); before = e2.total_vehicle_seconds
            e2.step(int(a))
            best = min(best, e2.total_vehicle_seconds - before + search(e2, h - 1))
        return best

    vals = []
    for a in (0, 1):
        e2 = env.clone(); before = e2.total_vehicle_seconds
        e2.step(a)
        vals.append(e2.total_vehicle_seconds - before + search(e2, H - 1))
    assert qk == pytest.approx(vals[0], rel=1e-10) and qs == pytest.approx(vals[1], rel=1e-10)


def test_queue_view_preserves_counts():
    env = _env(seed=4)
    qv = queue_view(env.density, env.cfg)
    assert np.allclose(qv.sum(axis=1), env.density.sum(axis=1))
    assert qv.max() <= env.cfg.jam_density + 1e-12


def test_aggregate_views():
    from traffic_cps.planner import aggregate_view
    env = _env(seed=6)
    cfg, rho = env.cfg, env.density
    for kind in ("stopline", "uniform"):
        v = aggregate_view(rho, cfg, kind)
        assert np.allclose(v.sum(axis=1), rho.sum(axis=1)) and v.max() <= cfg.jam_density + 1e-12
    s = aggregate_view(rho, cfg, "stopped")
    congested = (rho * (rho > cfg.critical_density + 1e-12)).sum(axis=1)
    assert np.allclose(s.sum(axis=1), congested)
    with pytest.raises(ValueError):
        aggregate_view(rho, cfg, "nonsense")
