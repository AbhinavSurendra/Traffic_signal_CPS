"""Project contribution (deliverable D4): spec-constrained adaptive MPC.

NOT IMPLEMENTED YET. This file fixes the interface and the plan so the team
can split the work. Read docs/model.md and docs/specs.md first.

Plan
----
1. Estimation (reuse ``srm.estimation``)
   * ``IntervalStateEstimator`` gives [x_lo, x_hi] from sparse mainline sensors.
   * ``refine_parameter`` (or the Li & Savla identification, D1) shrinks the
     parameter box ``ParamBox`` online.

2. Robust prediction inside the optimisation
   The embedding is itself a pair of CTM-like systems:
     lower:  n+ = n + inflow(x_lo; A) - phi(x_lo; B)
     upper:  n+ = n + inflow(x_hi; C) - phi(x_hi; D)
   Each min() can be relaxed exactly as in ``mpc_lp.NominalLPMPC``. Writing
   the UPPER system as LP constraints (with the planned releases r as shared
   decision variables) gives an over-approximation of every queue and density
   the true system can reach under the current box.

3. Specification as constraints
   * Storage part (a safety property, G q_r <= Qbar_r): linear constraints on
     the upper queues, q_hi[k, r] <= Qbar_r for all k. Hard, or soft with the
     slack reported as a certificate failure.
   * Recovery part (G(clear -> F_[0,tau] free-flow)): needs a disjunction over
     the window -> binary variables (MILP). Options: encode by hand (big-M,
     one binary per step in the window) or use ``stlpy`` (Kurtz & Lin).
   * Because every atom is decreasing in the state (srm.stl docs), checking
     the spec on the upper tube certifies every trajectory in the tube.

4. Receding horizon + recursive feasibility
   Terminal set: uncongested region (as in Li & Savla). The open question
   for the theory part (D5) is the demand region for which the spec is
   satisfiable for every parameter in the box; compare with the
   bounded-queue throughput region of Li & Savla.

Interface to keep: ``Controller.reset(net, scenario)`` and ``__call__(obs) -> u``.
"""
from __future__ import annotations

from .base import Controller


class RobustSTLMPC(Controller):
    name = "robust STL-MPC"

    def __init__(self, box, horizon: int = 30, period_steps: int = 6, tau_steps: int = 90,
                 sensor_cells=None, eps_n: float = 1.0):
        self.box, self.H, self.P, self.tau = box, horizon, period_steps, tau_steps
        self.sensor_cells, self.eps_n = sensor_cells, eps_n

    def __call__(self, obs):
        raise NotImplementedError("Deliverable D4: see module docstring for the plan.")
