import numpy as np

from srm.controllers import NoControl
from srm.ctm import step
from srm.sim import simulate


def test_conservation_and_bounds(net, scenario):
    tr = simulate(scenario, NoControl())
    arrivals = scenario.d_ramp.sum() + scenario.d_up.sum()
    in_system = tr["n"][-1].sum() + tr["q"][-1].sum() + tr["q_up"][-1]
    served = tr["exits"].sum() + tr["discharge"].sum()
    assert np.isclose(arrivals, in_system + served, rtol=1e-9)
    assert np.all(tr["n"] >= -1e-9) and np.all(tr["n"] <= net.n_jam + 1e-9)
    assert np.all(tr["q"] >= -1e-9)


def test_monotone_in_state(net):
    """With v + w <= 1 the step is order-preserving (no capacity drop)."""
    rng = np.random.default_rng(1)
    u = net.ramp_capacity * 0.5
    for _ in range(500):
        x = net.join(rng.random(net.n_cells) * net.n_jam, rng.random(net.n_cells) * 40, rng.random() * 30)
        dx = net.join(rng.random(net.n_cells) * 5, rng.random(net.n_cells) * 5, rng.random() * 5)
        y = np.minimum(x + dx, net.join(net.n_jam, np.full(net.n_cells, 1e6), 1e6))
        d = (np.full(net.n_cells, 2.0), 8.0)
        fx, _ = step(net, x, net.nominal, u, *d)
        fy, _ = step(net, y, net.nominal, u, *d)
        assert np.all(fy >= fx - 1e-9)


def test_metering_holds_vehicles_on_ramp(net, scenario):
    from srm.controllers import FixedRate
    tr = simulate(scenario, FixedRate(rate_vph=100.0))
    assert tr["q"][:, net.ramp_cells].max() > 20.0
