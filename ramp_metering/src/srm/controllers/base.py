"""Controller interface. A controller maps an observation to metering rates."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Observation:
    k: int                      # time step
    sensor_cells: np.ndarray    # indices of measured cells
    y_n: np.ndarray             # measured vehicles at sensor_cells
    q: np.ndarray               # ramp queues (length N; queue detectors assumed)
    d_ramp_prev: np.ndarray     # ramp arrivals in the previous step (veh/step)
    q_up: float = 0.0           # upstream mainline queue (if measured)


class Controller:
    """Subclasses implement ``__call__``. Output: metering rate per cell in veh/step
    (ignored where there is no ramp). The plant releases min(u, queue, space)."""

    name = "controller"

    def reset(self, net, scenario) -> None:
        self.net, self.sc = net, scenario

    def __call__(self, obs: Observation) -> np.ndarray:
        raise NotImplementedError


class NoControl(Controller):
    """Ramps discharge at their physical capacity (no metering)."""

    name = "no-control"

    def __call__(self, obs):
        return self.net.ramp_capacity.copy()


class FixedRate(Controller):
    name = "fixed-rate"

    def __init__(self, rate_vph: float):
        self.rate_vph = rate_vph

    def __call__(self, obs):
        return np.where(self.net.has_ramp, self.net.per_step(self.rate_vph), 0.0)
