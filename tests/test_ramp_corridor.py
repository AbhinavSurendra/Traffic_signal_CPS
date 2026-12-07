"""Corridor + metered on-ramp (traffic_cps/ramp_corridor.py)."""
import copy

import numpy as np
import pytest

from traffic_cps.network import A2, Corridor
from traffic_cps.policies import FixedTime
from traffic_cps.ramp_corridor import RampConfig, RampCorridor, certify_fixed_time

FIXED = FixedTime(24)
OPEN = RampConfig(storage=1e9, meter_rate=1e9, merge_capacity=1e9)


def _fixed(net):
    return [FIXED.act(net.view(j)) for j in (0, 1)]


def test_unconstrained_ramp_reproduces_corridor():
    rng = np.random.default_rng(0)
    ref, net = Corridor(offset=48), RampCorridor(ramp=OPEN, offset=48)
    for _ in range(400):
        arrivals = rng.poisson(0.23, size=3).astype(float)
        actions = _fixed(ref)
        info_ref = ref.step(actions, arrivals)
        info = net.step(actions, arrivals)
        np.testing.assert_allclose(net.density, ref.density, atol=1e-12)
        np.testing.assert_allclose(net.source_queue, ref.source_queue, atol=1e-12)
        assert info["ramp_in"] == pytest.approx(info_ref["sink"][1])   # J2 mainline exit enters the ramp
        assert not info["blocked_j2"]


def test_mass_balance_and_storage_bound_under_tight_metering():
    rng = np.random.default_rng(1)
    ramp = RampConfig(storage=12.0, meter_rate=0.08)
    net = RampCorridor(ramp=ramp, offset=48)
    arrived = exited = 0.0
    for _ in range(600):
        arrivals = rng.poisson(0.23, size=3).astype(float)
        info = net.step(_fixed(net), arrivals)
        arrived += arrivals.sum()
        exited += info["exits"].sum()
        assert -1e-10 <= net.ramp_queue <= ramp.storage + 1e-9
    assert net.mass == pytest.approx(arrived - exited, abs=1e-8)
    assert net.ramp_queue > ramp.storage - 1.0                     # the tight meter fills the ramp


def test_full_ramp_blocks_j2_and_meter_releases_space():
    ramp = RampConfig(storage=10.0, meter_rate=0.0)
    net = RampCorridor(ramp=ramp)
    net.density[A2, :] = net.cfg.critical_density                  # A2 has vehicles ready at J2
    net.ramp_queue = ramp.storage
    assert net.signals[1].green_approach == 0                        # offset 0: J2 starts on mainline green
    info = net.step([0, 0], np.zeros(3))
    assert info["served"][1] == 0 and info["blocked_j2"] and info["ramp_in"] == 0.0
    net.ramp = RampConfig(storage=10.0, meter_rate=0.2)
    info = net.step([0, 0], np.zeros(3))
    assert info["ramp_in"] == pytest.approx(0.2 * net.cfg.dt)        # discharge equals freed space
    assert info["blocked_j2"]


def test_step_is_order_preserving_without_override():
    rng = np.random.default_rng(2)
    ramp = RampConfig(storage=15.0, meter_rate=0.12)
    for _ in range(200):
        a = RampCorridor(ramp=ramp, offset=int(rng.integers(0, 58)))
        for _ in range(int(rng.integers(0, 80))):
            a.step(_fixed(a), rng.poisson(0.25, size=3).astype(float))
        b = copy.deepcopy(a)
        b.density = np.minimum(b.density + 0.02 * rng.random(b.density.shape), b.cfg.jam_density)
        b.source_queue = b.source_queue + rng.random(3)
        b.ramp_queue = min(b.ramp_queue + 3 * rng.random(), ramp.storage)
        for _ in range(30):
            actions = _fixed(a)
            arr = rng.poisson(0.25, size=3).astype(float)
            a.step(actions, arr, merge_capacity=0.5)
            b.step(actions, arr + 0.1, merge_capacity=0.4)
            assert np.all(b.density >= a.density - 1e-12)
            assert np.all(b.source_queue >= a.source_queue - 1e-12) and b.ramp_queue >= a.ramp_queue - 1e-12


def test_certificate_contains_random_trajectories():
    rng = np.random.default_rng(3)
    ramp = RampConfig(storage=20.0, meter_rate=0.18)
    lo, hi = np.full(3, 0.18), np.full(3, 0.24)
    cert = certify_fixed_time(lo, hi, ramp=ramp, horizon=400, merge_lo=0.45, merge_hi=0.5)
    for _ in range(40):
        net = RampCorridor(ramp=ramp, offset=48)
        for k in range(400):
            arrivals = (lo + (hi - lo) * rng.random(3)) * net.cfg.dt
            net.step(_fixed(net), arrivals, merge_capacity=rng.uniform(0.45, 0.5))
            assert cert.ramp_lo[k + 1] - 1e-9 <= net.ramp_queue <= cert.ramp_hi[k + 1] + 1e-9
            assert np.all(net.density >= cert.density_lo[k + 1] - 1e-12)
            assert np.all(net.density <= cert.density_hi[k + 1] + 1e-12)


def test_certificate_sign_and_override_refused():
    loose = certify_fixed_time(np.full(3, 0.10), np.full(3, 0.11), ramp=RampConfig(meter_rate=0.3), horizon=300)
    tight = certify_fixed_time(np.full(3, 0.25), np.full(3, 0.27), ramp=RampConfig(meter_rate=0.1), horizon=600)
    assert loose.robustness > 0 > tight.robustness
    with pytest.raises(ValueError):
        certify_fixed_time(np.zeros(3), np.zeros(3), ramp=RampConfig(override_fraction=0.8))
