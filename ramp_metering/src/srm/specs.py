"""The project's specifications, written with :mod:`srm.stl`.

phi_storage  = G ( AND_r  q_r(t) <= Qbar_r )                      ramp queues never spill back
phi_recovery = G ( clear(t) -> F_[0,tau] AND_i n_i(t) <= c * n_crit_i )   mainline recovers after an incident
phi          = phi_storage AND phi_recovery

Robustness units are vehicles. ``clear`` is a boolean signal that is true at
the step an incident is cleared (exogenous, known to the evaluator).
"""
from __future__ import annotations

import numpy as np

from .network import Network
from .stl import Always, And, Atom, Eventually, Flag, Formula, Implies


def storage_atom(net: Network) -> Atom:
    r = net.ramp_cells
    Qbar = net.ramp_storage[r]
    return Atom(lambda tr: np.min(Qbar[None, :] - tr["q"][:, r], axis=1),
                label="AND_r q_r <= Qbar_r", mono="dec")


def freeflow_atom(net: Network, margin: float = 1.0) -> Atom:
    nc = margin * net.n_crit
    return Atom(lambda tr: np.min(nc[None, :] - tr["n"], axis=1),
                label=f"AND_i n_i <= {margin:g} n_crit_i", mono="dec")


def storage_spec(net: Network) -> Formula:
    return Always(storage_atom(net))


def recovery_spec(net: Network, tau_steps: int, margin: float = 1.0) -> Formula:
    return Always(Implies(Flag("clear"), Eventually(freeflow_atom(net, margin), 0, tau_steps)))


def project_spec(net: Network, tau_steps: int, margin: float = 1.0) -> Formula:
    return And(storage_spec(net), recovery_spec(net, tau_steps, margin))
