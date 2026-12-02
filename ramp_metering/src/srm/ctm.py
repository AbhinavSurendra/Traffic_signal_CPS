"""Cell transmission model (CTM) on a line with metered on-ramps.

One step, for state x = (n, q, q_up), parameters p, metering rates u::

    S_i     = min(v_i n_i, Fs_i)                      sending
    R_i     = max(0, min(Fr_i, w_i (n_jam_i - n_i)))  receiving
    r_i     = min(u_i, q_i, R_i)                      ramp release (ramps get priority)
    a_i     = max(R_i - r_i, 0)                       space left for mainline
    phi_i   = min(S_i, a_{i+1} / (1 - beta_i))        total outflow of cell i (FIFO diverge)
    phi_N-1 = min(S_N-1, F_out)
    g_up    = min(q_up, F_in, a_0)                    upstream mainline entry
    n_i+    = n_i + (1 - beta_{i-1}) phi_{i-1} + r_i - phi_i      (cell 0: g_up + r_0 - phi_0)
    q_i+    = q_i + d_i - r_i
    q_up+   = q_up + d_up - g_up

With v_i + w_i <= 1 the map is monotone (order-preserving) in x, and each
flow is monotone in each (lifted) parameter. ``embedding.py`` relies on both.

``capacity_drop`` (plant only) lowers the sending capacity of a cell whose
vehicle count exceeds critical; it breaks monotonicity and is therefore NOT
used inside the embedding (see docs/model.md, open item M3).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .network import Network, Params


@dataclass
class Flows:
    S: np.ndarray
    R: np.ndarray
    r: np.ndarray        # ramp releases
    phi: np.ndarray      # total outflow of each cell (before the off-ramp split)
    g_up: float          # upstream mainline entry into cell 0
    inflow: np.ndarray   # total inflow into each cell (mainline + ramp)
    exits: np.ndarray    # off-ramp flows at the end of each cell
    discharge: float     # flow leaving the last cell downstream


def flows(net: Network, x: np.ndarray, p: Params, u: np.ndarray) -> Flows:
    n, q, q_up = net.split(x)
    S = np.minimum(p.v * n, p.Fs)
    R = np.maximum(np.minimum(p.Fr, p.w * (net.n_jam - n)), 0.0)
    r = np.where(net.has_ramp, np.minimum(np.minimum(u, q), R), 0.0)
    r = np.maximum(r, 0.0)
    a = np.maximum(R - r, 0.0)
    omb = 1.0 - p.beta
    phi = np.empty(net.n_cells)
    phi[:-1] = np.minimum(S[:-1], a[1:] / omb[:-1])
    phi[-1] = min(S[-1], p.F_out)
    phi = np.maximum(phi, 0.0)
    g_up = max(min(q_up, p.F_in, a[0]), 0.0)
    inflow = np.empty(net.n_cells)
    inflow[0] = g_up + r[0]
    inflow[1:] = omb[:-1] * phi[:-1] + r[1:]
    exits = np.zeros(net.n_cells)
    exits[:-1] = p.beta[:-1] * phi[:-1]
    return Flows(S, R, r, phi, g_up, inflow, exits, float(phi[-1]))


def step(net: Network, x: np.ndarray, p: Params, u: np.ndarray, d_ramp: np.ndarray,
         d_up: float, capacity_drop: float = 0.0) -> tuple[np.ndarray, Flows]:
    """Advance the plant one step. ``d_ramp``/``d_up`` are arrivals in veh/step."""
    n, q, q_up = net.split(x)
    if capacity_drop > 0.0:
        # A congested cell discharges (1 - drop) times the capacity of its downstream
        # boundary, i.e. the queue discharge rate of an active bottleneck is lower
        # than its free-flow capacity.
        congested = n > net.n_crit * (1.0 + 1e-9)
        boundary = np.empty(net.n_cells)
        boundary[:-1] = np.minimum(p.Fs[:-1], p.Fr[1:] / (1.0 - p.beta[:-1]))
        boundary[-1] = min(p.Fs[-1], p.F_out)
        p = p.with_(Fs=np.where(congested, (1.0 - capacity_drop) * boundary, p.Fs))
    f = flows(net, x, p, u)
    n_next = n + f.inflow - f.phi
    q_next = q + np.where(net.has_ramp, d_ramp, 0.0) - f.r
    q_up_next = q_up + d_up - f.g_up
    return net.join(n_next, q_next, q_up_next), f
