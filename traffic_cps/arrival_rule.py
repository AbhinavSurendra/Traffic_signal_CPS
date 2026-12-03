"""Arrival-curve delay balance (ADB): a one-cycle switching rule on stop-line arrival curves.

Hypothesis tested with this module: the road state matters for the switch decision only
through *when* each vehicle can reach the stop line, weighed against the lost time of a
switch. The rule therefore sees the state only as two per-second arrival curves, one per
approach, and compares a one-parameter family of plans with point (vertical) queues:

    plan c (c = 0, 1, ..., g_max - elapsed):
        keep the current green c more seconds, then request the switch;   (c = 0: switch now)
        afterwards every green is exhaustive: it ends once its own queue is empty and the
        other approach has a queue (after at least g_min), or at g_max; each switch costs
        the clearance L = yellow + all-red with no discharge.

Switch now iff plan 0 has strictly the lowest queueing delay over the horizon. The plans
differ only in the timing of the first switch; the exhaustive continuation is the optimal
queue-only policy of the reduced Bellman model (INVESTIGATION.md §2). (A first version that
served the current approach until the horizon after one red phase stranded later red
arrivals and was biased against switching early; the platoon-state check exposed it (98.75%
agreement, all misses with background arrivals) and it was replaced before any closed-loop
run.) There is
no fitted constant: the rule uses the signal timings (g_min, g_max, L), the saturation
rate mu, the free-flow travel time per cell and the planner horizon (60 s, as for the
exact planner in ``traffic_cps.planner``).

Arrival curve of one approach (``arrival_curve``):
  * vehicles in congested cells (density > critical) are queued: available in step 0;
  * a free-flowing vehicle in cell j reaches the stop line after its free-flow travel
    time to it, (n - 1 - j) dx / v_f;
  * the source queue and new arrivals (current visible rate held constant, the same
    forecast as the exact planner) enter at most at capacity and travel the whole road.
  View "stopped" drops the free-flowing vehicles on the road (what a stop-line queue
  detector, or max-pressure, sees); "stopline" puts every vehicle on the road in the
  queue (positions discarded, count matched). These mirror the views of the exact planner.

Single-platoon special case (derived in INVESTIGATION.md §3a): n_A vehicles arriving
after tau on the green approach, n_B queued on the red approach, no other traffic. Plan c
= tau + n_A/mu against plan 0 gives "switch iff tau > n_A (2L + (g_min - n_B/mu)^+) /
(n_A + n_B)". The rule above evaluates that balance on general arrival curves.
"""
from __future__ import annotations

import numpy as np

VIEWS = ("full", "stopped", "stopline")


def arrival_curve(density_row, source_queue, rate, cfg, T, view="full"):
    """Per-step stop-line arrivals a[0..T-1] (vehicles) for one approach under free flow."""
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}")
    n, dx, dt = cfg.n_cells, cfg.dx, cfg.dt
    a = np.zeros(T)
    mass = np.asarray(density_row, float) * dx
    congested = np.asarray(density_row) > cfg.critical_density + 1e-12
    if view == "stopline":
        a[0] += mass.sum()
    else:
        a[0] += mass[congested].sum()
        if view == "full":
            for j in np.flatnonzero(~congested & (mass > 0)):
                k = int(round((n - 1 - j) * dx / (cfg.free_speed * dt)))
                if k < T:
                    a[k] += mass[j]
    # upstream boundary: source queue and arrivals enter at most at capacity, then travel the road
    travel = int(round(n * dx / (cfg.free_speed * dt)))
    q, lam, cap = float(source_queue), float(rate) * dt, cfg.capacity * dt
    for u in range(max(0, T - travel)):
        e = min(q + lam, cap)
        q += lam - e
        a[u + travel] += e
    return a


def plan_costs(a_g, a_r, cfg, elapsed, horizon, eps=1e-9):
    """Queueing delay (vehicle-s) of plans c = 0..g_max-elapsed; a_g / a_r: arrivals on the green / red approach.

    Plan c keeps the current green for c more steps and then requests the switch. After
    that first switch every green is exhaustive: it ends once its own queue is empty and
    the other approach has a queue (after at least g_min), or at g_max. Exhaustive service
    is the optimal queue-only policy of the reduced Bellman model (INVESTIGATION.md §2),
    so the plans differ only in the timing of the first switch.
    """
    mu = cfg.saturation_rate * cfg.dt
    L = cfg.yellow + cfg.all_red
    cmax = max(0, cfg.green_max - elapsed)
    c = np.arange(cmax + 1)
    P = len(c)
    q = np.zeros((2, P))                      # row 0: current green approach, row 1: the other
    side = np.zeros(P, dtype=int)             # approach being served (or being cleared away from)
    first = c > 0                             # still in the initial keep segment
    clear = ~first                            # c = 0: clearance starts now
    clock = np.zeros(P, dtype=int)            # steps in the current green or clearance
    cost = np.zeros(P)
    idx = np.arange(P)
    for t in range(horizon):
        # transitions at the start of the step, as the controller would decide them
        end_first = first & (t >= c)
        first[end_first], clear[end_first], clock[end_first] = False, True, 0
        done = clear & (clock >= L)
        clear[done], side[done], clock[done] = False, 1 - side[done], 0
        own, other = q[side, idx], q[1 - side, idx]
        end = (~clear & ~first & (((clock >= cfg.green_min) & (own <= eps) & (other > eps))
                                  | (clock >= cfg.green_max)))
        clear[end], clock[end] = True, 0
        q[0] += a_g[t]
        q[1] += a_r[t]
        served = ~clear
        dep = np.where(served, np.minimum(q[side, idx], mu), 0.)
        q[side, idx] -= dep
        cost += q.sum(axis=0) * cfg.dt
        clock += 1
    return cost


class ArrivalCurveRule:
    """Switching policy: arrival-curve delay balance on the chosen state view.

    ``view`` is one of VIEWS for both approaches, or a pair (green-approach view,
    red-approach view) to give positions to one approach only (mechanism decomposition).
    """

    def __init__(self, view="full", horizon=60):
        pair = tuple(view) if isinstance(view, (tuple, list)) else (view, view)
        if len(pair) != 2 or any(v not in VIEWS for v in pair):
            raise ValueError(f"unknown view {view!r}")
        self.view, self.views, self.horizon = view, pair, int(horizon)

    def curves(self, env):
        g = env.signal.green_approach
        rate = env.demand_rate()
        a_g = arrival_curve(env.density[g], env.source_queue[g], rate[g], env.cfg, self.horizon, self.views[0])
        a_r = arrival_curve(env.density[1 - g], env.source_queue[1 - g], rate[1 - g], env.cfg, self.horizon, self.views[1])
        return a_g, a_r

    def costs(self, env):
        a_g, a_r = self.curves(env)
        return plan_costs(a_g, a_r, env.cfg, env.signal.elapsed, self.horizon)

    def act(self, env):
        legal = env.signal.legal_actions()
        if not legal[1]:
            return 0
        if not legal[0]:
            return 1
        cost = self.costs(env)
        return int(cost[0] < cost[1:].min() - 1e-9)


__all__ = ["ArrivalCurveRule", "arrival_curve", "plan_costs", "VIEWS"]
