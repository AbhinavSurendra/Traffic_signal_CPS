"""Certified bounds for a FIXED signal schedule under bounded demand and saturation uncertainty.

Why this works
--------------
For a fixed served sequence, the two-approach CTM of ``core.py`` is order-preserving
(monotone): more vehicles now, more arrivals, or a lower saturation rate never lead to
fewer vehicles later. Each flux is a min of terms that are nondecreasing in the upstream
state and nonincreasing in the downstream state; the CFL condition dt*max(v, w) <= dx keeps
every cell update nondecreasing in its own density, because with a triangular fundamental
diagram the sending slope (v, below critical) and the receiving slope (w, above critical)
are never active at the same density. So two fluid simulations bound every trajectory:

    lower: initial state lo, arrivals lam_lo*dt every step, saturation sat_hi
    upper: initial state hi, arrivals lam_hi*dt every step, saturation sat_lo

The bounds hold for ANY per-step arrivals in [lam_lo*dt, lam_hi*dt] and any (even
time-varying) saturation rate in [sat_lo, sat_hi]. ``tests/test_certify.py`` checks this.

What it does not cover
----------------------
* Feedback policies (max-pressure, DQN, the closed-loop planner): their schedule depends on
  the state, so first bound the schedule they can choose over the box. Not done here.
* Poisson realizations outside the envelope: per-step Poisson counts are unbounded, so this is
  a certificate for the fluid model with uncertain rates, not for every random arrival stream.

This mirrors the interval ("mixed-monotone") bounds used for ramp metering in
``ramp_metering/`` (see RESEARCH_DIRECTIONS.md); here every flux is monotone in the same
direction, so no parameter corners are needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import SignalController, TrafficConfig


def fluid_step(rho, q, arr, served, sat, cfg: TrafficConfig):
    """One step with the flux rules of ``planner.simulate`` / ``CTMIntersection.step``.

    rho (2, n) densities, q (2,) source queues, arr (2,) arrivals this step (vehicles),
    served in {-1, 0, 1}, sat the saturation rate (veh/s). Returns (rho+, q+, departures (2,)).
    """
    dt, dx, vf, w, kj, cap = cfg.dt, cfg.dx, cfg.free_speed, cfg.wave_speed, cfg.jam_density, cfg.capacity
    send = np.minimum(cap, vf * rho)
    recv = np.minimum(cap, w * (kj - rho))
    f_in = np.minimum((q + arr) / dt, recv[:, 0])
    f_int = np.minimum(send[:, :-1], recv[:, 1:])
    f_out = np.minimum(send[:, -1], sat) * (np.arange(2) == served)
    flux = np.concatenate([f_in[:, None], f_int, f_out[:, None]], axis=1)
    q_next = np.maximum(0.0, q + arr - f_in * dt)
    rho_next = np.clip(rho + dt / dx * (flux[:, :-1] - flux[:, 1:]), 0.0, kj)
    return rho_next, q_next, f_out * dt


def fixed_time_schedule(cfg: TrafficConfig, green_seconds: int, horizon: int | None = None) -> np.ndarray:
    """Served sequence (-1 none, 0 = A, 1 = B) of ``policies.FixedTime(green_seconds)`` from reset."""
    H = cfg.horizon if horizon is None else horizon
    sig = SignalController(cfg)
    served = np.empty(H, dtype=int)
    for k in range(H):
        legal = sig.legal_actions()
        action = int(legal[1] and sig.elapsed >= green_seconds)
        s, _ = sig.step(action)
        served[k] = -1 if s is None else s
    return served


@dataclass
class Certificate:
    rho_lo: np.ndarray        # (H+1, 2, n)
    rho_hi: np.ndarray
    q_lo: np.ndarray          # (H+1, 2)
    q_hi: np.ndarray
    cost_lo: float            # vehicle-seconds, same definition as planner.simulate
    cost_hi: float
    limit: float              # boundary_queue_limit

    @property
    def max_queue_hi(self) -> np.ndarray:
        """Certified worst-case source queue per approach over the horizon."""
        return self.q_hi.max(axis=0)

    @property
    def spill_robustness(self) -> float:
        """Lower bound on the robustness of G(q_A <= limit and q_B <= limit), in vehicles.
        >= 0 certifies no spillback for every input in the envelope."""
        return float(self.limit - self.q_hi.max())


def certify(served, lam_lo, lam_hi, cfg: TrafficConfig, sat_lo=None, sat_hi=None,
            rho0_lo=None, rho0_hi=None, q0_lo=None, q0_hi=None) -> Certificate:
    """Bound every trajectory of the schedule ``served`` (H,) for arrival rates in
    [lam_lo, lam_hi] (each (H, 2) or (2,)) and saturation in [sat_lo, sat_hi]."""
    served = np.asarray(served, int)
    H, n = len(served), cfg.n_cells
    lam_lo = np.broadcast_to(np.asarray(lam_lo, float), (H, 2))
    lam_hi = np.broadcast_to(np.asarray(lam_hi, float), (H, 2))
    if np.any(lam_lo > lam_hi):
        raise ValueError("lam_lo must not exceed lam_hi")
    sat_lo = cfg.saturation_rate if sat_lo is None else sat_lo
    sat_hi = cfg.saturation_rate if sat_hi is None else sat_hi
    zeros_rho, zeros_q = np.zeros((2, n)), np.zeros(2)
    r_lo = zeros_rho.copy() if rho0_lo is None else np.array(rho0_lo, float)
    r_hi = zeros_rho.copy() if rho0_hi is None else np.array(rho0_hi, float)
    ql = zeros_q.copy() if q0_lo is None else np.array(q0_lo, float)
    qh = zeros_q.copy() if q0_hi is None else np.array(q0_hi, float)

    rho_lo, rho_hi = np.empty((H + 1, 2, n)), np.empty((H + 1, 2, n))
    q_lo, q_hi = np.empty((H + 1, 2)), np.empty((H + 1, 2))
    rho_lo[0], rho_hi[0], q_lo[0], q_hi[0] = r_lo, r_hi, ql, qh
    cost_lo = cost_hi = 0.0
    for k in range(H):
        cost_lo += (rho_lo[k].sum() * cfg.dx + q_lo[k].sum()) * cfg.dt
        cost_hi += (rho_hi[k].sum() * cfg.dx + q_hi[k].sum()) * cfg.dt
        rho_lo[k + 1], q_lo[k + 1], _ = fluid_step(rho_lo[k], q_lo[k], lam_lo[k] * cfg.dt, served[k], sat_hi, cfg)
        rho_hi[k + 1], q_hi[k + 1], _ = fluid_step(rho_hi[k], q_hi[k], lam_hi[k] * cfg.dt, served[k], sat_lo, cfg)
    return Certificate(rho_lo, rho_hi, q_lo, q_hi, float(cost_lo), float(cost_hi), cfg.boundary_queue_limit)
