import numpy as np

from srm import ParamBox
from srm.ctm import step
from srm.estimation import IntervalStateEstimator, refine_parameter


def test_state_estimator_contains_truth(net, scenario):
    rng = np.random.default_rng(3)
    box = ParamBox.around(net.nominal, rel=0.05)
    sensors = [0, 3, 5, 7]
    x = net.join(net.n_crit * 0.6, np.where(net.has_ramp, 5.0, 0.0), 2.0)
    est = IntervalStateEstimator(net, box, x * 0.8, x * 1.2 + 1, sensors, eps_n=0.5)
    u = net.ramp_capacity * 0.5
    for k in range(300, 420):
        d = (scenario.d_ramp[k], scenario.d_up[k])
        p = box.sample(rng)
        x, _ = step(net, x, p, u, *d)
        est.predict(u, d, d)
        n, q, _ = net.split(x)
        est.update(n[sensors] + rng.uniform(-0.5, 0.5, len(sensors)), q)
        assert np.all(est.lo <= x + 1e-7) and np.all(x <= est.hi + 1e-7)


def test_refine_free_flow_speed(net, scenario):
    """Free flow, all cells measured: the falsification shrinks the v-interval around the truth."""
    box = ParamBox.around(net.nominal, rel=0.2)
    x = net.join(net.n_crit * 0.6, np.zeros(net.n_cells), 0.0)
    u = net.ramp_capacity
    d = (scenario.d_ramp[0], scenario.d_up[0])
    x_next, _ = step(net, x, net.nominal, u, *d)
    sensors = np.arange(net.n_cells)
    new = refine_parameter(net, box, "v", x, x, u, d, d, x_next[sensors], sensors, eps_n=0.2, splits=16)
    v_true = net.nominal.v[0]
    assert new.lo.v[0] <= v_true <= new.hi.v[0]
    assert (new.hi.v[0] - new.lo.v[0]) < 0.5 * (box.hi.v[0] - box.lo.v[0])
