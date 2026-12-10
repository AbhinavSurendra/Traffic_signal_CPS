"""Replay real logged traffic through the CTM simulator under (a) the real signal plan and (b) our policies.

The simulator core is unchanged. Real arrivals are injected by swapping the environment's RNG for a trace, and
the real controller's logged green groups are injected by swapping in a schedule-driven signal object.
Both runs see byte-identical arrivals; the policies only see what they would see online (the physical state
and a *causal* trailing-60-s arrival-rate estimate, never future arrivals).
"""
from __future__ import annotations

import numpy as np

from real_data import RealData, scale_arrivals  # noqa: F401  (dashboard/ is on sys.path)
from sim_view import CFG, PHASE_LABEL, _CFG, make_policy, snapshot  # noqa: F401
from traffic_cps.core import CTMIntersection, TrafficConfig

RATE_WINDOW = 60


class TraceRng:
    """Stands in for numpy's Generator: poisson() returns the next logged arrival counts."""

    def __init__(self, counts: np.ndarray):
        self.counts, self.i = counts, 0

    def poisson(self, lam):
        v = self.counts[self.i]
        self.i += 1
        return np.array(v, dtype=float)


class ScheduleSignal:
    """Signal whose served approach each second is taken from the real controller's log."""

    def __init__(self, served):
        self.served, self.i = served, 0
        self.phase, self.elapsed = 2, 0

    green_approach = property(lambda self: None if self.phase == 2 else (0 if self.phase == 0 else 1))

    def legal_actions(self):
        return np.array([True, False])

    def step(self, action):
        s = int(self.served[min(self.i, len(self.served) - 1)])
        self.i += 1
        new = 0 if s == 0 else 3 if s == 1 else 2
        self.elapsed = self.elapsed + 1 if new == self.phase else 1
        self.phase = new
        return (None if s < 0 else s), new


def _make_env(arrivals, history, signal=None):
    cfg = TrafficConfig(**{**_CFG["traffic_config"], "horizon": 10**6})
    env = CTMIntersection(cfg)
    env.reset(seed=0, profile="constant", demand=(0.05, 0.05))
    env.rng = TraceRng(arrivals)
    full = np.concatenate([history, arrivals])
    h = len(history)

    def causal_rate(t=None):  # mean arrival rate (veh/s) over the last RATE_WINDOW seconds already observed
        k = h + env.t
        return np.maximum(full[max(0, k - RATE_WINDOW):k].mean(axis=0), 0.0) if k > 0 else np.zeros(2)

    env.demand_rate = causal_rate
    if signal is not None:
        env.signal = signal
    return env


class ReplaySession:
    def __init__(self, data: RealData, start: str, duration: int, scale: float, policy_name: str):
        w = data.window(start, duration)
        self.arr = scale_arrivals(np.concatenate([w["history"], w["arrivals"]]), scale)
        h = len(w["history"])
        self.hist, self.arrivals, self.duration = self.arr[:h], self.arr[h:], duration
        self.real = _make_env(self.arrivals, self.hist, ScheduleSignal(w["served"]))
        self.pol_env = _make_env(self.arrivals, self.hist)
        self.policy_name, self.policy = policy_name, make_policy(policy_name)
        self.scale, self.start = scale, start
        self.log: list[dict] = []
        self.green_pol = self.green_real = 0

    def set_policy(self, name):
        if name != self.policy_name:
            self.policy, self.policy_name = make_policy(name), name

    def q_values(self):
        if hasattr(self.policy, "net"):
            import torch
            with torch.no_grad():
                q = self.policy.net(torch.as_tensor(self.pol_env.observation(), dtype=torch.float32)).numpy()
            return float(q[0]), float(q[1])
        return None

    def step(self):
        env = self.pol_env
        legal = env.signal.legal_actions().copy()
        q = self.q_values()
        a = int(self.policy.act(env))
        before = (env.signal.phase, env.signal.elapsed)
        self.green_pol += env.step(a)[3]["green"] >= 0
        self.green_real += self.real.step(0)[3]["green"] >= 0
        self.log.append(dict(t=env.t, phase=PHASE_LABEL[int(before[0])], clock=int(before[1]),
                             legal="both" if legal.all() else "keep" if legal[0] else "switch",
                             action="SWITCH" if a else "keep", by="model",
                             q_keep=None if q is None else round(q[0], 3),
                             q_switch=None if q is None else round(q[1], 3), why=""))
        return self.log[-1]


def run_window(data: RealData, start: str, duration: int, scale: float, policy_name: str | None):
    """Non-interactive run used by the benchmark. policy_name=None replays the real signal plan."""
    w = data.window(start, duration)
    arr = scale_arrivals(np.concatenate([w["history"], w["arrivals"]]), scale)
    h = len(w["history"])
    hist, arrivals = arr[:h], arr[h:]
    if policy_name is None:
        env, pol = _make_env(arrivals, hist, ScheduleSignal(w["served"])), None
    else:
        env, pol = _make_env(arrivals, hist), make_policy(policy_name)
    switches = green_s = 0
    for _ in range(duration):
        a = 0 if pol is None else int(pol.act(env))
        if pol is not None and a == 1 and env.signal.phase in (0, 3):
            switches += 1
        info = env.step(a)[3]
        green_s += info["green"] >= 0
    if pol is None:
        sv = np.asarray(w["served"])
        switches = int(np.sum((sv[1:] != sv[:-1]) & (sv[1:] >= 0)))   # green onsets of either group
    return dict(start=start, scale=scale, policy="Real signal plan" if pol is None else policy_name,
                arrived=float(env.cumulative_arrivals.sum()), exited=float(env.cumulative_departures.sum()),
                veh_s=float(env.total_vehicle_seconds), end_in_system=float(env.total_vehicle_count),
                green_share=green_s / duration, switches=switches)
