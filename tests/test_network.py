import numpy as np
import pytest

from traffic_cps.core import CTMIntersection, SignalController, TrafficConfig
from traffic_cps.network import A1, A2, Corridor
from traffic_cps.policies import FixedTime


def test_isolated_downstream_regression_and_observations():
    cfg = TrafficConfig(stochastic_arrivals=False)
    single = CTMIntersection(cfg)
    rates = np.array([0., .2])
    single.reset(demand=rates, profile="constant")
    corridor = Corridor(cfg, rates=(0., 0., .2))
    policy = FixedTime(16)
    for _ in range(120):
        view = corridor.view(1)
        np.testing.assert_array_equal(view.observation(), single.observation())
        action = policy.act(single)
        trace = corridor.step([policy.act(corridor.view(0)), action], [0., 0., .2])
        single.step(action)
        assert abs(trace["residual"]) < 1e-12
        np.testing.assert_allclose(corridor.density[2:], single.density, atol=1e-14)
        np.testing.assert_allclose(corridor.view(1).source_queue, single.source_queue, atol=1e-14)
        assert corridor.cost == pytest.approx(single.total_vehicle_seconds)


def test_internal_transfer_is_bounded_and_conservative():
    net = Corridor()
    net.density[A1, -1] = net.cfg.jam_density
    initial = net.mass
    trace = net.step([0, 0], [0., 0., 0.])
    assert trace["flux"][A1, -1] == pytest.approx(.56)
    assert trace["flux"][A2, 0] == trace["flux"][A1, -1]
    assert trace["flux"][A2, -1] == 0.
    assert net.mass == pytest.approx(initial)
    assert net.internal_forecast == pytest.approx(.056)


def test_upstream_adapter_preserves_features_with_open_receiving_link():
    cfg = TrafficConfig(stochastic_arrivals=False)
    single = CTMIntersection(cfg)
    single.reset(demand=[.2, .24], profile="constant")
    single.density[0, -1] = .09
    single.source_queue[:] = [1., 2.]
    corridor = Corridor(cfg, rates=(.2, .24, .15))
    corridor.density[:2] = single.density
    corridor.source_queue[:2] = single.source_queue
    for _ in range(16):
        observed = corridor.view(0).observation()
        np.testing.assert_array_equal(observed, single.observation())
        masked = corridor.view(0, observe_rates=False).observation()
        np.testing.assert_array_equal(masked[22:24], [0., 0.])
        np.testing.assert_array_equal(masked[:22], observed[:22])
        np.testing.assert_array_equal(masked[24:], observed[24:])
        u = FixedTime(8).act(single)
        corridor.step([u, 0], [.2, .24, .15])
        single.step(u)
    np.testing.assert_allclose(corridor.density[:2], single.density, atol=1e-12)


def test_block_release_and_signal_order():
    def initial():
        net = Corridor()
        net.density[[A1, A2]] = net.cfg.jam_density
        return net

    normal, reversed_order = initial(), initial()
    first = normal.step([0, 0], [0., 0., 0.])
    assert first["blocked"] and first["flux"][A1, -1] == 0.
    assert first["flux"][A2, -1] == pytest.approx(.56)
    reversed_order.step([0, 0], [0., 0., 0.], signal_order=(1, 0))
    policy = FixedTime(24)
    eventually_admitted = False
    for _ in range(119):
        actions = [policy.act(normal.view(j)) for j in (0, 1)]
        info = normal.step(actions, [1., 0., .1])
        mirror = reversed_order.step(actions, [1., 0., .1], signal_order=(1, 0))
        np.testing.assert_array_equal(info["flux"], mirror["flux"])
        assert abs(info["residual"]) < 1e-10
        assert all(g in (-1, 0, 1) for g in info["served"])
        assert np.count_nonzero(info["flux"][0:2, -1] > 1e-10) <= 1
        assert np.count_nonzero(info["flux"][2:4, -1] > 1e-10) <= 1
        assert normal.source_queue.min() >= -1e-12
        assert normal.density.min() >= -1e-12 and normal.density.max() <= .15 + 1e-12
        eventually_admitted |= info["flux"][A1, -1] > 1e-8
    assert eventually_admitted
    assert normal.source_queue[0] > 0


def test_invalid_actions_leave_both_signals_unchanged():
    net = Corridor()
    with pytest.raises(ValueError, match="illegal"):
        net.step([0, 1], [0., 0., 0.])
    assert net.signals[0].elapsed == net.signals[1].elapsed == 0
    assert isinstance(net.signals[0], SignalController)
    with pytest.raises(ValueError, match="CFL"):
        TrafficConfig(dt=2.)
