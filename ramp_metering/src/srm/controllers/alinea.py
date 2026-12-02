"""ALINEA local ramp metering, with the two standard ways of handling ramp storage.

* ``override``: field practice. When the queue reaches ``override_frac`` of
  storage, metering is suspended (ramp released at capacity). PATH field data
  show this costs about 10% of bottleneck discharge.
* ``queue_mgmt``: Smaragdis & Papageorgiou (2003) queue-management term
  u_Q = (q - q_target)/P + d_prev; the applied rate is max(u_ALINEA, u_Q).
  Heuristic: no guarantee under demand or parameter error.

ALINEA (Papageorgiou et al., 1991) in density form:
    u(k) = u(k-1) + K_R (k_target - k_meas(k))   [veh/h, k in veh/mi/lane]
"""
from __future__ import annotations

import numpy as np

from .base import Controller, Observation


class ALINEA(Controller):
    def __init__(self, K_R: float = 25.0, target_ratio: float = 0.95, period_steps: int = 6,
                 u_min_vph: float = 200.0, override: bool = False, override_frac: float = 0.8,
                 queue_mgmt: bool = False, q_target_frac: float = 0.8, name: str | None = None):
        self.K_R, self.target_ratio, self.P = K_R, target_ratio, period_steps
        self.u_min_vph = u_min_vph
        self.override, self.override_frac = override, override_frac
        self.queue_mgmt, self.q_target_frac = queue_mgmt, q_target_frac
        suffix = ("+override" if override else "") + ("+queue-mgmt" if queue_mgmt else "")
        self.name = name or ("ALINEA" + suffix)

    def reset(self, net, scenario):
        super().reset(net, scenario)
        self.u_vph = np.where(net.has_ramp, net.vph(net.ramp_capacity), 0.0)
        self.k_target = self.target_ratio * net.n_crit / (net.length_mi * net.lanes)  # veh/mi/lane

    def _density(self, obs: Observation, i: int) -> float:
        """Density (veh/mi/lane) at the merge cell, or the nearest measured cell downstream."""
        net = self.net
        cells = list(obs.sensor_cells)
        for j in range(i, net.n_cells):
            if j in cells:
                return obs.y_n[cells.index(j)] / (net.length_mi[j] * net.lanes[j])
        raise ValueError(f"ALINEA needs a sensor at or downstream of cell {i}")

    def __call__(self, obs: Observation) -> np.ndarray:
        net = self.net
        u_max_vph = net.vph(net.ramp_capacity)
        if obs.k % self.P == 0:
            for i in net.ramp_cells:
                k_meas = self._density(obs, i)
                self.u_vph[i] = np.clip(self.u_vph[i] + self.K_R * (self.k_target[i] - k_meas),
                                        self.u_min_vph, u_max_vph[i])
        u = net.per_step(self.u_vph)
        for i in net.ramp_cells:
            Qbar = net.ramp_storage[i]
            if self.queue_mgmt:
                u_q = (obs.q[i] - self.q_target_frac * Qbar) / self.P + obs.d_ramp_prev[i]
                u[i] = max(u[i], u_q)
            if self.override and obs.q[i] >= self.override_frac * Qbar:
                u[i] = net.ramp_capacity[i]
        return np.minimum(u, net.ramp_capacity)
