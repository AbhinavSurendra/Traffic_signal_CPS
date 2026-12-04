from collections import deque

import numpy as np
import pytest

from traffic_cps.core import TrafficConfig
from traffic_cps.planner import simulate
from traffic_cps.rl import _replay_transition


@pytest.mark.parametrize("terminal", [True, False])
def test_multistep_replay_preserves_discount_and_final_mask(terminal):
    mask = np.array([False, True])
    pending = deque([
        ("s0", 0, -2., "s1", False, np.array([True, True])),
        ("s1", 1, -4., "s2", terminal, mask),
    ])
    obs, action, reward, successor, bootstrap, next_mask = _replay_transition(pending, .5)
    assert (obs, action, reward, successor) == ("s0", 0, -4., "s2")
    assert bootstrap == (0. if terminal else .25)
    np.testing.assert_array_equal(next_mask, mask)
    assert _replay_transition(pending, .5)[:5] == (
        "s1", 1, -4., "s2", 0. if terminal else .5)
    assert not pending


def test_planner_discount_uses_physical_time_at_substeps():
    cfg = TrafficConfig(dt=.5)
    rho = np.zeros((2, cfg.n_cells))
    rho[0, -1] = 1 / cfg.dx
    served = np.full((1, 3), -1)
    rates = np.zeros((3, 2))
    args = (rho, np.zeros(2), served, rates, cfg)
    np.testing.assert_allclose(simulate(*args), [1.5])
    np.testing.assert_allclose(simulate(*args, discount_per_second=.25), [.5 * (1 + .5 + .25)])


def test_metering_retains_vehicles_in_the_source_queue():
    cfg = TrafficConfig(n_cells=1)
    rho = np.zeros((2, 1))
    source = np.array([1., 0.])
    served = np.zeros((1, 3), dtype=int)
    rates = np.zeros((3, 2))
    caps = np.full_like(rates, cfg.capacity)
    caps[0, 0] = 0.
    np.testing.assert_allclose(simulate(rho, source, served, rates, cfg), [2.44])
    np.testing.assert_allclose(
        simulate(rho, source, served, rates, cfg, entrance_caps=caps), [3.])
    with pytest.raises(ValueError, match="entrance_caps"):
        simulate(rho, source, served, rates, cfg, entrance_caps=caps[:1])
