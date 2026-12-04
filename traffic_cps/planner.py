"""Exact finite-horizon counterfactual planning on the full CTM state.

For deterministic (fluid) arrivals the CTM is a deterministic system, so the
optimal cost-to-go over a horizon H is the minimum over all legal switching
schedules. ``CTMPlanner`` enumerates every schedule the signal automaton allows
(switch times on a 1 s grid, or a coarser grid for later decisions), simulates
all of them at once with the same update as ``CTMIntersection.step`` (same flux
rules, same order, same cost), and returns the first-action values

    Q(keep)   = min over schedules that keep the current green this second,
    Q(switch) = min over schedules that request the switch now.

No surrogate model is fitted. The result is exact for the deterministic CTM over
the stated horizon (no terminal cost); with stochastic arrivals it is a
certainty-equivalent planner and is used in closed loop as model-predictive
control (re-planned every second).

``aggregate`` gives the same planner a count-based view with positions removed
(``aggregate_view``): ``"stopline"`` (or True) packs each road's vehicles into a
standing queue against the stop line (the CTM form of a vertical point queue,
matched count); ``"uniform"`` spreads them evenly; ``"stopped"`` keeps only the
vehicles in congested cells. Comparing with the full state isolates the value of
spatial (wave) information.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from .core import CTMIntersection, Phase


@lru_cache(maxsize=4096)
def _patterns(elapsed, T, gmin, gmax, clear, grid):
    """All served-approach patterns over T steps from a green with given elapsed time.

    Returns an int8 array (S, T): 0 = current green approach served, 1 = the other
    approach, -1 = clearance (yellow or all-red). Switch times after the first
    step are restricted to multiples of ``grid`` (plus the forced maximum);
    the first step always offers both legal actions.
    """
    out = []

    def rec(prefix, who, e, T_left, first):
        if T_left <= 0:
            out.append(prefix[:T])
            return
        lo = max(0, gmin - e)
        hi = gmax - e                      # forced switch at this step at the latest
        if T_left <= hi:                   # may keep to the end of the horizon
            out.append((prefix + [who] * T_left)[:T])
        for k in range(lo, min(hi, T_left - 1) + 1):
            if not (first and k == 0) and k != hi and k % grid:
                continue
            seq = prefix + [who] * k + [-1] * clear
            rec(seq, 1 - who, 0, T_left - k - clear, False)

    rec([], 0, elapsed, T, True)
    return np.array(out, dtype=np.int8)


def queue_view(density, cfg, counts=None):
    """Same vehicles per road (or the given counts), packed at jam density against the stop line."""
    out = np.zeros_like(density)
    cap = cfg.jam_density * cfg.dx
    for a in range(density.shape[0]):
        rem = float(density[a].sum() * cfg.dx if counts is None else counts[a])
        for c in range(cfg.n_cells - 1, -1, -1):
            put = min(rem, cap)
            out[a, c] = put / cfg.dx
            rem -= put
            if rem <= 1e-12:
                break
    return out


def aggregate_view(density, cfg, kind):
    """Count-based views of the road state (positions discarded).

    stopline  every vehicle on the road packed against the stop line (matched count);
    uniform   the road's vehicles spread evenly along it (matched count);
    stopped   only vehicles in congested cells (density above critical), packed against the
              stop line; free-flowing vehicles are not seen (what a stop-line queue detector,
              or the max-pressure baseline, observes).
    """
    if kind in (True, "stopline"):
        return queue_view(density, cfg)
    if kind == "uniform":
        return np.repeat(density.mean(axis=1, keepdims=True), cfg.n_cells, axis=1)
    if kind == "stopped":
        counts = (density * (density > cfg.critical_density + 1e-12)).sum(axis=1) * cfg.dx
        return queue_view(density, cfg, counts=counts)
    raise ValueError(f"unknown aggregate view {kind!r}")


class CTMPlanner:
    def __init__(self, horizon=60, grid=1, forecast="current", aggregate=False):
        if forecast not in ("current", "profile"):
            raise ValueError("forecast must be 'current' or 'profile'")
        self.horizon, self.grid, self.forecast, self.aggregate = int(horizon), int(grid), forecast, aggregate

    def rates(self, env):
        if self.forecast == "current":
            return np.repeat(env.demand_rate()[None, :], self.horizon, axis=0)
        return np.array([env.demand_rate(env.t + k) for k in range(self.horizon)])

    def q_values(self, env, density=None, source_queue=None, rates=None):
        """(Q_keep, Q_switch) in vehicle-seconds; None for an action that is not legal."""
        cfg = env.cfg
        green = env.signal.green_approach
        if green is None:
            raise ValueError("Planner decisions are only defined during a green phase")
        legal = env.signal.legal_actions()
        rho0 = env.density if density is None else density
        if self.aggregate:
            rho0 = aggregate_view(rho0, cfg, self.aggregate)
        q0 = env.source_queue if source_queue is None else source_queue
        lam = self.rates(env) if rates is None else rates
        pats = _patterns(env.signal.elapsed, self.horizon, cfg.green_min, cfg.green_max,
                         cfg.yellow + cfg.all_red, self.grid)
        served = np.where(pats < 0, -1, np.where(pats == 0, green, 1 - green))
        cost = simulate(rho0, q0, served, lam, cfg)
        first_switch = pats[:, 0] < 0
        qk = float(cost[~first_switch].min()) if legal[0] and (~first_switch).any() else None
        qs = float(cost[first_switch].min()) if legal[1] and first_switch.any() else None
        return qk, qs

    def act(self, env):
        legal = env.signal.legal_actions()
        if not legal[1]:
            return 0
        if not legal[0]:
            return 1
        qk, qs = self.q_values(env)
        return int(qs < qk - 1e-9)


def simulate(rho0, q0, served, lam, cfg, *, discount_per_second=1.0, entrance_caps=None):
    """Vehicle-seconds of each schedule; replicates CTMIntersection.step for deterministic arrivals.

    rho0 (2, n) densities, q0 (2,) source queues, served (S, H) in {-1, 0, 1},
    lam (H, 2) arrival rates. Discounting, when requested, uses physical time.
    entrance_caps optionally sets an additional admission limit in veh/s at
    each step for each approach; vehicles held back remain in the source queue.
    """
    S, H = served.shape
    rho = np.repeat(np.asarray(rho0, float)[None], S, axis=0)
    q = np.repeat(np.asarray(q0, float)[None], S, axis=0)
    cost = np.zeros(S)
    dt, dx, vf, w, kj = cfg.dt, cfg.dx, cfg.free_speed, cfg.wave_speed, cfg.jam_density
    cap, sat = cfg.capacity, cfg.saturation_rate
    if entrance_caps is not None:
        entrance_caps = np.asarray(entrance_caps, dtype=float)
        if (entrance_caps.shape != (H, 2) or not np.isfinite(entrance_caps).all()
                or np.any(entrance_caps < 0)):
            raise ValueError("entrance_caps must be finite nonnegative rates of shape (H, 2)")
    for k in range(H):
        occupancy = rho.sum(axis=2).sum(axis=1) * dx + q.sum(axis=1)
        cost += occupancy * dt * discount_per_second ** (k * dt)
        arr = lam[k] * dt
        send = np.minimum(cap, vf * rho)
        recv = np.minimum(cap, w * (kj - rho))
        f_in = np.minimum((q + arr[None, :]) / dt, recv[:, :, 0])
        if entrance_caps is not None:
            f_in = np.minimum(f_in, entrance_caps[k])
        f_int = np.minimum(send[:, :, :-1], recv[:, :, 1:])
        f_out = np.minimum(send[:, :, -1], sat) * (served[:, k][:, None] == np.arange(2)[None, :])
        flux = np.concatenate([f_in[:, :, None], f_int, f_out[:, :, None]], axis=2)
        q = np.maximum(0., q + arr[None, :] - f_in * dt)
        rho = np.clip(rho + dt / dx * (flux[:, :, :-1] - flux[:, :, 1:]), 0., kj)
    return cost


def schedule_actions(pattern):
    """Turn a relative served pattern into the keep/switch action sequence for env.step."""
    acts = []
    for k, p in enumerate(pattern):
        prev = pattern[k - 1] if k else 0
        acts.append(1 if (p < 0 and (k == 0 or prev >= 0)) else 0)
    return acts


__all__ = ["CTMPlanner", "simulate", "queue_view", "aggregate_view", "schedule_actions", "_patterns", "Phase", "CTMIntersection"]
