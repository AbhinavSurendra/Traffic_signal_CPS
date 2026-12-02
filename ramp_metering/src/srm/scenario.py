"""Demand profiles and incidents: everything exogenous that drives a run.

Configured in YAML (see configs/toy_line.yaml)::

    horizon_min: 180
    demand:
      upstream: {base_vph: 3000, peak_vph: 4000, rise: [30, 45], fall: [105, 120]}
      ramps:
        1: {base_vph: 400, peak_vph: 600, rise: [30, 45], fall: [105, 120]}
    incidents:
      - {cell: 6, start_min: 120, end_min: 130, capacity_factor: 0.6}
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .network import Network, Params


def trapezoid(t_min: np.ndarray, base: float, peak: float, rise, fall) -> np.ndarray:
    """Base -> linear ramp up over ``rise`` -> peak -> ramp down over ``fall`` -> base."""
    t = np.asarray(t_min, float)
    up = np.clip((t - rise[0]) / max(rise[1] - rise[0], 1e-9), 0, 1)
    down = np.clip((fall[1] - t) / max(fall[1] - fall[0], 1e-9), 0, 1)
    return base + (peak - base) * np.minimum(up, down)


@dataclass
class Incident:
    cell: int
    start_min: float
    end_min: float
    capacity_factor: float


@dataclass
class Scenario:
    net: Network
    T: int                          # number of steps
    d_ramp: np.ndarray              # (T, N) veh/step
    d_up: np.ndarray                # (T,) veh/step
    incidents: list[Incident] = field(default_factory=list)

    @property
    def t_min(self) -> np.ndarray:
        return np.arange(self.T) * self.net.dt_h * 60.0

    def params_at(self, k: int, base: Params | None = None) -> Params:
        """True parameters at step k (nominal unless an incident is active)."""
        p = base or self.net.nominal
        t = k * self.net.dt_h * 60.0
        for inc in self.incidents:
            if inc.start_min <= t < inc.end_min:
                p = p.scaled_capacity(inc.cell, inc.capacity_factor)
        return p

    def clear_flags(self) -> np.ndarray:
        """Boolean signal: True at the step each incident is cleared."""
        flags = np.zeros(self.T, bool)
        for inc in self.incidents:
            k = int(round(inc.end_min / (self.net.dt_h * 60.0)))
            if 0 <= k < self.T:
                flags[k] = True
        return flags

    @staticmethod
    def from_config(net: Network, cfg: dict, demand_scale: float = 1.0) -> Scenario:
        T = int(round(cfg["horizon_min"] / (net.dt_h * 60.0)))
        t = np.arange(T) * net.dt_h * 60.0
        dem = cfg["demand"]
        up = dem["upstream"]
        d_up = net.per_step(trapezoid(t, up["base_vph"], up["peak_vph"], up["rise"], up["fall"]))
        d_ramp = np.zeros((T, net.n_cells))
        for cell, spec in (dem.get("ramps") or {}).items():
            d_ramp[:, int(cell)] = net.per_step(
                trapezoid(t, spec["base_vph"], spec["peak_vph"], spec["rise"], spec["fall"]))
        incs = [Incident(**i) for i in (cfg.get("incidents") or [])]
        return Scenario(net, T, demand_scale * d_ramp, demand_scale * d_up, incs)
