"""Conservative CTM coupling for a two-signal corridor with one shared link."""
from __future__ import annotations

from collections import deque

import numpy as np

from .core import CTMIntersection, SignalController, TrafficConfig, receiving_flux, sending_flux

A1, B1, A2, B2 = range(4)
EXTERNAL = (A1, B1, B2)
SINKS = (B1, A2, B2)
MOVEMENTS = ((A1, B1), (A2, B2))


def corridor_flux(cfg, density, queues, arrivals, served):
    """Compute all fluxes from one state, optionally batched over schedules."""
    sending = sending_flux(cfg, density)
    receiving = receiving_flux(cfg, density)
    inlet = np.empty(density.shape[:-1])
    inlet[..., EXTERNAL] = np.minimum((queues + arrivals) / cfg.dt, receiving[..., EXTERNAL, 0])
    active = (served[..., :, None] == np.arange(2)).reshape(density.shape[:-1])
    outlet = np.minimum(sending[..., :, -1], cfg.saturation_rate) * active
    outlet[..., A1] = np.minimum(outlet[..., A1], receiving[..., A2, 0])
    inlet[..., A2] = outlet[..., A1]
    inner = np.minimum(sending[..., :-1], receiving[..., 1:])
    return np.concatenate((inlet[..., None], inner, outlet[..., None]), axis=-1)


class JunctionView:
    """Expose only the fields available to a frozen isolated controller."""

    def __init__(self, corridor, junction, observe_rates):
        self.cfg = corridor.cfg
        self.observe_rates = observe_rates
        self.signal = corridor.signals[junction]
        self.density = corridor.density[2 * junction:2 * junction + 2]
        self.source_queue = (corridor.source_queue[:2] if junction == 0
                             else np.array([0., corridor.source_queue[2]]))
        self.rates = (corridor.rates[:2] if junction == 0 else
                      np.array([corridor.internal_forecast, corridor.rates[2]]))

    def demand_rate(self):
        return self.rates.copy()

    def observation(self):
        obs = CTMIntersection.observation(self)
        if not self.observe_rates:
            obs[2 * self.cfg.n_cells + 2:2 * self.cfg.n_cells + 4] = 0.
        return obs

    road_vehicle_count = CTMIntersection.road_vehicle_count
    congested_vehicle_count = CTMIntersection.congested_vehicle_count


class Corridor:
    """J1 sends mainline flow into A2, which J2 serves as its main approach."""

    def __init__(self, cfg=None, rates=(0., 0., 0.), *, window=10, offset=0):
        self.cfg = cfg or TrafficConfig()
        self.rates = np.asarray(rates, dtype=float)
        if self.rates.shape != (3,) or not np.isfinite(self.rates).all() or (self.rates < 0).any():
            raise ValueError("expected three nonnegative external intensities")
        if not isinstance(window, int) or window < 1 or not 0 <= offset < 2 * (24 + self.cfg.yellow + self.cfg.all_red):
            raise ValueError("invalid causal window or fixed-time offset")
        self.density = np.zeros((4, self.cfg.n_cells))
        self.source_queue = np.zeros(3)
        self.signals = (SignalController(self.cfg), SignalController(self.cfg))
        for _ in range(offset):
            clock = self.signals[1]
            clock.step(int(clock.legal_actions()[1] and clock.elapsed >= 24))
        self.inflow = deque([0.] * window, maxlen=window)
        self.cost = 0.
        self.t = 0

    @property
    def internal_forecast(self):
        return sum(self.inflow) / len(self.inflow)

    @property
    def mass(self):
        return float(self.density.sum() * self.cfg.dx + self.source_queue.sum())

    def view(self, junction, *, observe_rates=True):
        return JunctionView(self, junction, observe_rates)

    def step(self, actions, arrivals, *, signal_order=(0, 1)):
        arrivals = np.asarray(arrivals, dtype=float)
        if arrivals.shape != (3,) or not np.isfinite(arrivals).all() or (arrivals < 0).any():
            raise ValueError("expected three nonnegative external arrival masses")
        if len(actions) != 2 or any(a not in (0, 1) or not sig.legal_actions()[a]
                                    for a, sig in zip(actions, self.signals)):
            raise ValueError("illegal corridor action")
        if tuple(sorted(signal_order)) != (0, 1):
            raise ValueError("invalid signal evaluation order")
        before = self.mass
        before_road = self.density.sum(axis=1) * self.cfg.dx
        before_queue = self.source_queue.copy()
        supply = receiving_flux(self.cfg, self.density[A2, 0])
        send = min(self.cfg.saturation_rate, sending_flux(self.cfg, self.density[A1, -1]))
        served, phases = np.empty(2, dtype=int), np.empty(2, dtype=int)
        for j in signal_order:
            green, phase = self.signals[j].step(actions[j])
            served[j] = -1 if green is None else green
            phases[j] = phase
        flux = corridor_flux(self.cfg, self.density, self.source_queue, arrivals, served)
        self.density += (flux[:, :-1] - flux[:, 1:]) * (self.cfg.dt / self.cfg.dx)
        self.source_queue += arrivals - self.cfg.dt * flux[EXTERNAL, 0]
        sink = flux[SINKS, -1] * self.cfg.dt
        residual = self.mass - before - arrivals.sum() + sink.sum()
        if (abs(residual) > 1e-9 or self.density.min() < -1e-10
                or self.density.max() > self.cfg.jam_density + 1e-10 or self.source_queue.min() < -1e-10):
            raise RuntimeError("network mass or state bounds violated")
        self.cost += before * self.cfg.dt
        self.t += 1
        self.inflow.append(float(flux[A1, -1]))
        return dict(mass=before, road_mass=before_road, source=before_queue, flux=flux,
                    arrivals=arrivals, sink=sink, phases=phases, served=served,
                    receiving=supply, send=send, blocked=bool(served[0] == 0 and send - supply > 1e-9),
                    residual=residual)


class ReceivingPressure:
    """Local heuristic using upstream excess density minus receiving-link excess."""

    def __init__(self, margin=8.):
        self.margin = margin

    def act(self, corridor, junction):
        view = corridor.view(junction)
        legal = view.signal.legal_actions()
        if not legal.all():
            return int(legal[1])
        pressure = view.congested_vehicle_count
        if junction == 0:
            excess = np.maximum(corridor.density[A2] - view.cfg.critical_density, 0.)
            pressure[0] -= excess.sum() * view.cfg.dx
        green = view.signal.green_approach
        return int(pressure[1 - green] > pressure[green] + self.margin)
