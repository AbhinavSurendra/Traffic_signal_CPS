"""Two-signal corridor whose mainline exit feeds a metered freeway on-ramp with finite storage.

Street-freeway coupling (RESEARCH_DIRECTIONS.md, ramp_metering/)
----------------------------------------------------------------
``network.Corridor`` lets J2's mainline discharge leave through an unrestricted sink. Here that
discharge enters an on-ramp: a point queue holding at most ``storage`` vehicles, released into
the freeway at ``min(meter rate, merge capacity, queue / dt)``. When the ramp is full, J2's
mainline green can discharge only into the space the meter frees, so the ramp queue spills back
onto A2 and, through A2's receiving supply, onto J1 (the downstream-supply mechanism of
INVESTIGATION.md section 12).

All fluxes use one pre-step snapshot, as in ``Corridor``. The ramp's receiving supply counts the
space released by the meter in the same step::

    release = min(u, merge_capacity, q / dt)
    supply  = (storage - q) / dt + release
    f_A2,out = min(S(last A2 cell), mu, supply) while J2 serves the mainline
    q+      = q + dt * f_A2,out - dt * release          (0 <= q+ <= storage)

Network occupancy now includes the ramp queue: N = links + external source queues + ramp, and
N+ - N = arrivals - dt * (B1 exit + ramp release + B2 exit). Internal transfers cancel.

With ``override_fraction`` set, the meter switches to the merge capacity when the queue reaches
that fraction of storage (field "queue override"). Without it, for a fixed signal schedule and
fixed meter and merge rates, the step is order-preserving in the state, the arrivals and the
merge capacity, which ``certify_fixed_time`` uses to bound every trajectory in an envelope.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import receiving_flux, sending_flux
from .network import A1, A2, B1, B2, EXTERNAL, Corridor, corridor_flux
from .policies import FixedTime


@dataclass(frozen=True)
class RampConfig:
    storage: float = 20.0               # vehicles before the queue reaches J2 (about 150 m, one lane)
    meter_rate: float = 0.25            # veh/s, metering rate u
    merge_capacity: float = 0.5         # veh/s, physical ramp discharge into the freeway
    override_fraction: float | None = None   # queue override threshold as a fraction of storage

    def __post_init__(self):
        if not (self.storage > 0 and self.meter_rate >= 0 and self.merge_capacity >= 0):
            raise ValueError("storage must be positive and rates nonnegative")
        if self.override_fraction is not None and not 0 < self.override_fraction <= 1:
            raise ValueError("override_fraction must lie in (0, 1]")


class RampCorridor(Corridor):
    """``Corridor`` whose J2 mainline exit is a finite-storage metered on-ramp."""

    def __init__(self, cfg=None, rates=(0., 0., 0.), *, ramp: RampConfig | None = None,
                 window=10, offset=0):
        super().__init__(cfg, rates, window=window, offset=offset)
        self.ramp = ramp or RampConfig()
        self.ramp_queue = 0.0

    @property
    def mass(self):
        return super().mass + float(self.ramp_queue)

    def meter(self, merge_capacity=None):
        """Metering rate and release (veh/s) for the current pre-step ramp queue."""
        cap = self.ramp.merge_capacity if merge_capacity is None else float(merge_capacity)
        u = self.ramp.meter_rate
        override = (self.ramp.override_fraction is not None
                    and self.ramp_queue >= self.ramp.override_fraction * self.ramp.storage)
        if override:
            u = cap
        release = max(min(u, cap, self.ramp_queue / self.cfg.dt), 0.)
        return u, release, override

    def step(self, actions, arrivals, *, merge_capacity=None, signal_order=(0, 1)):
        cfg = self.cfg
        arrivals = np.asarray(arrivals, dtype=float)
        if arrivals.shape != (3,) or not np.isfinite(arrivals).all() or (arrivals < 0).any():
            raise ValueError("expected three nonnegative external arrival masses")
        if len(actions) != 2 or any(a not in (0, 1) or not sig.legal_actions()[a]
                                    for a, sig in zip(actions, self.signals)):
            raise ValueError("illegal corridor action")
        if tuple(sorted(signal_order)) != (0, 1):
            raise ValueError("invalid signal evaluation order")
        before = self.mass
        q = float(self.ramp_queue)
        u, release, override = self.meter(merge_capacity)
        ramp_supply = max((self.ramp.storage - q) / cfg.dt + release, 0.)
        supply = receiving_flux(cfg, self.density[A2, 0])
        send_1 = min(cfg.saturation_rate, sending_flux(cfg, self.density[A1, -1]))
        send_2 = min(cfg.saturation_rate, sending_flux(cfg, self.density[A2, -1]))
        served, phases = np.empty(2, dtype=int), np.empty(2, dtype=int)
        for j in signal_order:
            green, phase = self.signals[j].step(actions[j])
            served[j] = -1 if green is None else green
            phases[j] = phase
        flux = corridor_flux(cfg, self.density, self.source_queue, arrivals, served)
        flux[A2, -1] = min(flux[A2, -1], ramp_supply)
        self.density += (flux[:, :-1] - flux[:, 1:]) * (cfg.dt / cfg.dx)
        self.source_queue += arrivals - cfg.dt * flux[EXTERNAL, 0]
        ramp_in = flux[A2, -1] * cfg.dt
        self.ramp_queue = q + ramp_in - release * cfg.dt
        exits = np.array([flux[B1, -1], release, flux[B2, -1]]) * cfg.dt
        residual = self.mass - before - arrivals.sum() + exits.sum()
        if (abs(residual) > 1e-9 or self.density.min() < -1e-10
                or self.density.max() > cfg.jam_density + 1e-10 or self.source_queue.min() < -1e-10
                or not -1e-10 <= self.ramp_queue <= self.ramp.storage + 1e-9):
            raise RuntimeError("network mass or state bounds violated")
        self.cost += before * cfg.dt
        self.t += 1
        self.inflow.append(float(flux[A1, -1]))
        return dict(mass=before, flux=flux, arrivals=arrivals, exits=exits, phases=phases,
                    served=served, receiving=supply, send=send_1,
                    blocked=bool(served[0] == 0 and send_1 - supply > 1e-9),
                    blocked_j2=bool(served[1] == 0 and send_2 - ramp_supply > 1e-9),
                    ramp_queue=q, ramp_in=ramp_in, release=release * cfg.dt, meter_rate=u,
                    ramp_supply=ramp_supply, override=override, residual=residual)


@dataclass
class RampCertificate:
    t: np.ndarray
    ramp_lo: np.ndarray
    ramp_hi: np.ndarray
    density_lo: np.ndarray
    density_hi: np.ndarray
    cost_lo: float
    cost_hi: float
    margin: float            # storage - mu*dt: below it the ramp can always absorb a full green

    @property
    def robustness(self) -> float:
        """Lower bound, in vehicles, on min_t (storage - mu*dt - q_ramp(t)) over the envelope.
        >= 0 certifies that the ramp never limits J2's mainline discharge."""
        return float(self.margin - self.ramp_hi.max())


def certify_fixed_time(lam_lo, lam_hi, *, ramp: RampConfig, cfg=None, horizon=600, green=24,
                       offset=48, merge_lo=None, merge_hi=None) -> RampCertificate:
    """Bounds for fixed-time signals (``FixedTime(green)``, J2 advanced by ``offset`` s) and a fixed
    meter rate, over every per-step arrival sequence in [lam_lo, lam_hi] * dt (per source, (3,) or
    (horizon, 3)) and merge capacity in [merge_lo, merge_hi]. No queue override (not monotone)."""
    if ramp.override_fraction is not None:
        raise ValueError("queue override is not order-preserving; certify the fixed-rate meter")
    lo_net = RampCorridor(cfg, ramp=ramp, offset=offset)
    hi_net = RampCorridor(cfg, ramp=ramp, offset=offset)
    dt = lo_net.cfg.dt
    lam_lo = np.broadcast_to(np.asarray(lam_lo, float), (horizon, 3))
    lam_hi = np.broadcast_to(np.asarray(lam_hi, float), (horizon, 3))
    if np.any(lam_lo > lam_hi):
        raise ValueError("lam_lo must not exceed lam_hi")
    merge_lo = ramp.merge_capacity if merge_lo is None else merge_lo
    merge_hi = ramp.merge_capacity if merge_hi is None else merge_hi
    policy = FixedTime(green)
    ramp_lo, ramp_hi = [lo_net.ramp_queue], [hi_net.ramp_queue]
    dens_lo, dens_hi = [lo_net.density.copy()], [hi_net.density.copy()]
    for k in range(horizon):
        actions = [policy.act(lo_net.view(j)) for j in (0, 1)]
        assert actions == [policy.act(hi_net.view(j)) for j in (0, 1)]   # state-independent plan
        lo_net.step(actions, lam_lo[k] * dt, merge_capacity=merge_hi)
        hi_net.step(actions, lam_hi[k] * dt, merge_capacity=merge_lo)
        ramp_lo.append(lo_net.ramp_queue)
        ramp_hi.append(hi_net.ramp_queue)
        dens_lo.append(lo_net.density.copy())
        dens_hi.append(hi_net.density.copy())
    margin = ramp.storage - lo_net.cfg.saturation_rate * dt
    return RampCertificate(np.arange(horizon + 1), np.array(ramp_lo), np.array(ramp_hi),
                           np.array(dens_lo), np.array(dens_hi), lo_net.cost, hi_net.cost, margin)
