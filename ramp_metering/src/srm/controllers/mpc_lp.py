"""Nominal MPC: linear program on the relaxed CTM (Gomes & Horowitz 2006 style).

Known parameters, full-state feedback, perfect demand forecast. The min()
terms of the CTM are relaxed to inequalities; minimising total time spent
makes the relaxation tight in most cases. The ramp-storage part of the spec
is a soft constraint q <= Qbar + s with a large penalty on s.

This is the NOMINAL starting point. The project's contribution replaces the
nominal model by the embedding bounds (robust) and the estimator (adaptive):
see ``robust_stl_mpc.py``.
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np

from .base import Controller, Observation


class NominalLPMPC(Controller):
    def __init__(self, horizon: int = 30, period_steps: int = 6, storage: bool = True,
                 slack_weight: float = 1e3, flow_reward: float = 1e-3, storage_margin: float = 1.0,
                 solver: str | None = None, name: str | None = None):
        self.H, self.P = horizon, period_steps
        self.storage_margin = storage_margin  # veh kept free on every ramp (constraint tightening)
        self.storage, self.slack_weight, self.flow_reward = storage, slack_weight, flow_reward
        self.solver = solver
        self.name = name or ("MPC (storage-constrained)" if storage else "MPC (TTS only)")

    # ------------------------------------------------------------------
    def reset(self, net, scenario):
        super().reset(net, scenario)
        self._build()
        self.plan, self.k_plan = None, -10**9
        self.max_slack = 0.0

    def _build(self):
        net, H, N = self.net, self.H, self.net.n_cells
        p = net.nominal
        tile = lambda a: np.tile(np.asarray(a, float), (H, 1))  # noqa: E731

        self.x_n0, self.x_q0 = cp.Parameter(N, nonneg=True), cp.Parameter(N, nonneg=True)
        self.x_qu0 = cp.Parameter(nonneg=True)
        self.d_r, self.d_u = cp.Parameter((H, N), nonneg=True), cp.Parameter(H, nonneg=True)

        n, q, qu = cp.Variable((H + 1, N)), cp.Variable((H + 1, N)), cp.Variable(H + 1)
        phi, r = cp.Variable((H, N), nonneg=True), cp.Variable((H, N), nonneg=True)
        g = cp.Variable(H, nonneg=True)
        s = cp.Variable((H, N), nonneg=True)

        omb = 1.0 - p.beta
        main_in = cp.multiply(phi[:, :-1], tile(omb[:-1]))          # mainline inflow into cells 1..N-1
        in_rest = main_in + r[:, 1:]
        in_0 = g + r[:, 0]
        nonramp = np.flatnonzero(~net.has_ramp)

        cons = [n[0] == self.x_n0, q[0] == self.x_q0, qu[0] == self.x_qu0,
                n >= 0, q >= 0, qu >= 0,
                phi <= cp.multiply(tile(p.v), n[:-1]), phi <= tile(p.Fs), phi[:, -1] <= p.F_out,
                in_rest <= tile(p.Fr[1:]),
                in_rest <= cp.multiply(tile(p.w[1:]), tile(net.n_jam[1:]) - n[:-1, 1:]),
                in_0 <= p.Fr[0], in_0 <= cp.multiply(p.w[0], net.n_jam[0] - n[:-1, 0]),
                g <= p.F_in, g <= qu[:-1],
                r <= q[:-1], r <= tile(net.ramp_capacity),
                n[1:, 1:] == n[:-1, 1:] + in_rest - phi[:, 1:],
                n[1:, 0] == n[:-1, 0] + in_0 - phi[:, 0],
                q[1:] == q[:-1] + self.d_r - r,
                qu[1:] == qu[:-1] + self.d_u - g]
        if len(nonramp):
            cons.append(r[:, nonramp] == 0)
        if self.storage:
            ramps = net.ramp_cells
            cons.append(q[1:, ramps] <= tile(net.ramp_storage - self.storage_margin)[:, ramps] + s[:, ramps])
        tts = net.dt_h * (cp.sum(n) + cp.sum(q) + cp.sum(qu))
        obj = tts + self.slack_weight * cp.sum(s) - self.flow_reward * (cp.sum(phi) + cp.sum(r) + cp.sum(g))
        self.prob = cp.Problem(cp.Minimize(obj), cons)
        self.vars = dict(n=n, q=q, r=r, s=s)

    def _forecast(self, k):
        sc, H = self.sc, self.H
        idx = np.minimum(np.arange(k, k + H), sc.T - 1)
        return sc.d_ramp[idx], sc.d_up[idx]

    def __call__(self, obs: Observation) -> np.ndarray:
        net = self.net
        if len(obs.sensor_cells) != net.n_cells:
            raise ValueError("NominalLPMPC needs full-state feedback; use an estimator otherwise")
        if self.plan is None or obs.k - self.k_plan >= self.P:
            self.x_n0.value = np.clip(obs.y_n, 0, None)
            self.x_q0.value = np.clip(obs.q, 0, None)
            self.x_qu0.value = max(obs.q_up, 0.0)
            self.d_r.value, self.d_u.value = self._forecast(obs.k)
            self.prob.solve(solver=self.solver or ("HIGHS" if "HIGHS" in cp.installed_solvers() else None))
            if self.prob.status not in ("optimal", "optimal_inaccurate"):
                raise RuntimeError(f"MPC LP status {self.prob.status} at step {obs.k}")
            self.plan, self.k_plan = np.maximum(self.vars["r"].value, 0.0), obs.k
            self.max_slack = max(self.max_slack, float(self.vars["s"].value.max()))
        u = self.plan[min(obs.k - self.k_plan, self.H - 1)].copy()
        # Small floor so a ramp is never shut completely because the plan rounded to zero.
        return np.where(net.has_ramp, np.maximum(u, 1e-6), 0.0)
