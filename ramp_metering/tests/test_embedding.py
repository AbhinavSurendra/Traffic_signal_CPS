"""Soundness of the mixed-monotone embedding: every sampled trajectory stays in the tube."""
import numpy as np
import pytest

from srm import ParamBox
from srm.ctm import step
from srm.embedding import reach_tube


@pytest.mark.parametrize("tie", [True, False])
def test_tube_contains_samples(net, scenario, tie):
    rng = np.random.default_rng(0)
    H = 240                                   # 40 minutes
    k0 = 300                                  # start in the peak
    box = ParamBox.around(net.nominal, rel=0.10, beta_abs=0.03)
    u_seq = np.tile(net.ramp_capacity * 0.4, (H, 1))
    d_r, d_u = scenario.d_ramp[k0:k0 + H], scenario.d_up[k0:k0 + H]
    d_lo = [(0.9 * d_r[k], 0.9 * d_u[k]) for k in range(H)]
    d_hi = [(1.1 * d_r[k], 1.1 * d_u[k]) for k in range(H)]
    x0 = net.join(net.n_crit * 0.8, np.where(net.has_ramp, 10.0, 0.0), 5.0)
    x0_lo, x0_hi = x0 * 0.95, x0 * 1.05
    lo, hi = reach_tube(net, x0_lo, x0_hi, box, u_seq, d_lo, d_hi)
    assert np.all(lo <= hi + 1e-9)

    for _ in range(60):
        x = x0_lo + (x0_hi - x0_lo) * rng.random(net.nx)
        for k in range(H):
            p = box.sample(rng, tie_capacity=tie)            # time-varying parameters are covered too
            a = rng.random()
            dr = (1 - a) * d_lo[k][0] + a * d_hi[k][0]
            du = (1 - a) * d_lo[k][1] + a * d_hi[k][1]
            x, _ = step(net, x, p, u_seq[k], dr, du)
            assert np.all(x >= lo[k + 1] - 1e-7), f"below lower bound at step {k + 1}"
            assert np.all(x <= hi[k + 1] + 1e-7), f"above upper bound at step {k + 1}"


def test_tube_is_exact_without_uncertainty(net, scenario):
    H = 50
    box = ParamBox(net.nominal, net.nominal)
    u_seq = np.tile(net.ramp_capacity * 0.4, (H, 1))
    d = [(scenario.d_ramp[k], scenario.d_up[k]) for k in range(H)]
    x0 = net.join(net.n_crit * 0.5, np.zeros(net.n_cells), 0.0)
    lo, hi = reach_tube(net, x0, x0, box, u_seq, d, d)
    np.testing.assert_allclose(lo, hi, atol=1e-9)
