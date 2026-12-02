import numpy as np

from srm.specs import recovery_spec, storage_spec
from srm.stl import Always, Atom, Eventually


def _traj(net, T=20, q_val=10.0, n_val=None):
    n = np.tile(net.n_crit * 0.5 if n_val is None else n_val, (T, 1))
    q = np.zeros((T, net.n_cells))
    q[:, net.ramp_cells] = q_val
    return dict(n=n, q=q, q_up=np.zeros(T), clear=np.zeros(T, bool))


def test_storage_sign(net):
    ok = _traj(net, q_val=10.0)
    bad = _traj(net, q_val=net.ramp_storage[net.ramp_cells].max() + 5)
    assert storage_spec(net).rho(ok)[0] > 0
    assert storage_spec(net).rho(bad)[0] < 0


def test_recovery_window(net):
    T, tau = 40, 10
    tr = _traj(net, T, n_val=net.n_crit * 2.0)
    tr["clear"][5] = True
    tr["n"][12:] = net.n_crit * 0.5          # free flow 7 steps after clearance
    assert recovery_spec(net, tau).rho(tr)[0] > 0
    tr["n"][12:20] = net.n_crit * 2.0        # now free flow only after 15 steps
    assert recovery_spec(net, tau).rho(tr)[0] < 0


def test_temporal_operators():
    x = np.array([3.0, -1.0, 2.0, 5.0])
    a = Atom(lambda tr: tr["x"], "x>=0")
    assert np.allclose(Always(a).rho({"x": x}), [-1, -1, 2, 5])
    assert np.allclose(Eventually(a, 0, 1).rho({"x": x}), [3, 2, 5, 5])


def test_lower_bound_on_tube(net):
    lo, hi = _traj(net, q_val=5.0), _traj(net, q_val=20.0)
    mid = _traj(net, q_val=12.0)
    spec = storage_spec(net)
    assert spec.rho_lower(lo, hi)[0] <= spec.rho(mid)[0]
