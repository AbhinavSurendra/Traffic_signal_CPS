"""Certified bounds for fixed signal schedules (traffic_cps/certify.py)."""
from dataclasses import replace

import numpy as np

from traffic_cps.certify import certify, fixed_time_schedule, fluid_step
from traffic_cps.core import CTMIntersection, TrafficConfig
from traffic_cps.planner import simulate
from traffic_cps.policies import FixedTime


def test_fixed_time_schedule_matches_env_and_cost_matches_planner():
    cfg = replace(TrafficConfig(), stochastic_arrivals=False, horizon=200)
    demand = np.array([0.22, 0.25])
    env = CTMIntersection(cfg)
    env.reset(seed=0, demand=demand, profile="constant")
    pol, served_env, rho_env = FixedTime(24), [], [env.density.copy()]
    for _ in range(cfg.horizon):
        _, _, _, info = env.step(pol.act(env))
        served_env.append(info["green"])
        rho_env.append(env.density.copy())
    served = fixed_time_schedule(cfg, 24)
    assert np.array_equal(served, np.array(served_env))

    c = certify(served, demand, demand, cfg)
    assert np.allclose(c.rho_lo, np.array(rho_env)) and np.allclose(c.rho_hi, c.rho_lo)
    lam = np.repeat(demand[None], cfg.horizon, axis=0)
    assert np.isclose(c.cost_lo, simulate(np.zeros((2, cfg.n_cells)), np.zeros(2), served[None], lam, cfg)[0])
    assert np.isclose(env.total_vehicle_seconds, c.cost_lo)


def test_bounds_contain_every_trajectory_in_the_envelope():
    cfg = TrafficConfig()
    rng = np.random.default_rng(0)
    H = 300
    served = fixed_time_schedule(cfg, 24, H)
    lam_lo, lam_hi = np.array([0.18, 0.20]), np.array([0.26, 0.29])
    sat_lo, sat_hi = 0.52, 0.56
    rho0_lo = np.full((2, cfg.n_cells), 0.01)
    rho0_hi = np.full((2, cfg.n_cells), 0.05)
    c = certify(served, lam_lo, lam_hi, cfg, sat_lo, sat_hi, rho0_lo, rho0_hi, [0, 0], [3, 3])
    for _ in range(200):
        rho = rho0_lo + (rho0_hi - rho0_lo) * rng.random(rho0_lo.shape)
        q = 3 * rng.random(2)
        for k in range(H):
            arr = (lam_lo + (lam_hi - lam_lo) * rng.random(2)) * cfg.dt
            rho, q, _ = fluid_step(rho, q, arr, served[k], rng.uniform(sat_lo, sat_hi), cfg)
            assert np.all(rho >= c.rho_lo[k + 1] - 1e-12) and np.all(rho <= c.rho_hi[k + 1] + 1e-12)
            assert np.all(q >= c.q_lo[k + 1] - 1e-12) and np.all(q <= c.q_hi[k + 1] + 1e-12)


def test_step_is_order_preserving():
    cfg = TrafficConfig()
    rng = np.random.default_rng(1)
    for _ in range(2000):
        rho = rng.random((2, cfg.n_cells)) * cfg.jam_density
        q = rng.random(2) * 20
        drho = rng.random((2, cfg.n_cells)) * 0.02
        dq = rng.random(2) * 2
        arr = rng.random(2)
        served = int(rng.integers(-1, 2))
        a = fluid_step(rho, q, arr, served, 0.56, cfg)
        b = fluid_step(np.minimum(rho + drho, cfg.jam_density), q + dq, arr + 0.1, served, 0.50, cfg)
        assert np.all(b[0] >= a[0] - 1e-12) and np.all(b[1] >= a[1] - 1e-12)


def test_spill_robustness_sign():
    cfg = TrafficConfig()
    served = fixed_time_schedule(cfg, 24)
    # over 300 s the 22.5-vehicle road absorbs a lot; the source queue passes 45 only near 0.45 veh/s
    assert certify(served, [0.15, 0.15], [0.16, 0.16], cfg).spill_robustness > 0
    assert certify(served, [0.45, 0.45], [0.47, 0.47], cfg).spill_robustness < 0
