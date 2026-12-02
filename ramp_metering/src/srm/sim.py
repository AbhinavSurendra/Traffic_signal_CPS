"""Closed-loop simulation: plant (CTM, optionally with capacity drop) + controller."""
from __future__ import annotations

import numpy as np

from .controllers.base import Controller, Observation
from .ctm import step
from .scenario import Scenario


def simulate(sc: Scenario, controller: Controller, sensor_cells=None, noise_std: float = 0.0,
             x0: np.ndarray | None = None, seed: int = 0, capacity_drop: float | None = None) -> dict:
    """Run one scenario. Returns a trajectory dict with arrays over time.

    Keys: ``n`` (T+1, N), ``q`` (T+1, N), ``q_up`` (T+1,), ``u`` (T, N),
    ``r`` (T, N) ramp releases, ``exits`` (T, N), ``discharge`` (T,), ``clear`` (T+1,) bool.
    """
    net = sc.net
    rng = np.random.default_rng(seed)
    sensors = np.arange(net.n_cells) if sensor_cells is None else np.asarray(sensor_cells, int)
    cd = net.capacity_drop if capacity_drop is None else capacity_drop
    x = net.zero_state() if x0 is None else np.array(x0, float)
    N, T = net.n_cells, sc.T

    n_hist, q_hist, qu_hist = np.zeros((T + 1, N)), np.zeros((T + 1, N)), np.zeros(T + 1)
    u_hist, r_hist, ex_hist, dis_hist = (np.zeros((T, N)), np.zeros((T, N)),
                                         np.zeros((T, N)), np.zeros(T))
    n_hist[0], q_hist[0], qu_hist[0] = net.split(x)
    controller.reset(net, sc)
    for k in range(T):
        n, q, q_up = net.split(x)
        y = n[sensors] + noise_std * rng.standard_normal(len(sensors))
        obs = Observation(k=k, sensor_cells=sensors, y_n=np.maximum(y, 0.0), q=q.copy(),
                          d_ramp_prev=sc.d_ramp[k - 1] if k > 0 else sc.d_ramp[0], q_up=q_up)
        u = np.asarray(controller(obs), float)
        x, f = step(net, x, sc.params_at(k), u, sc.d_ramp[k], sc.d_up[k], capacity_drop=cd)
        n_hist[k + 1], q_hist[k + 1], qu_hist[k + 1] = net.split(x)
        u_hist[k], r_hist[k], ex_hist[k], dis_hist[k] = u, f.r, f.exits, f.discharge
    clear = np.concatenate([[False], sc.clear_flags()])
    return dict(n=n_hist, q=q_hist, q_up=qu_hist, u=u_hist, r=r_hist, exits=ex_hist,
                discharge=dis_hist, clear=clear, dt_h=net.dt_h)
