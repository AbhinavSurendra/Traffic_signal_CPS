"""Mixed-monotone embedding of the CTM: sound interval bounds under parameter
and demand uncertainty.

Idea (docs/model.md has the proof sketch)
-----------------------------------------
The CTM step ``x+ = f(x, p, d)`` is

* monotone in the state x (needs v + w <= 1, beta < 1), and
* monotone in every lifted parameter, with a sign that depends only on
  whether the parameter feeds an *inflow* or an *outflow* of the cell.

So four parameter corners suffice, independent of the network size:

====  ====================================  ==========================
name  choice                                 used for
====  ====================================  ==========================
A     v, w, Fs, Fr, F_in, F_out low; beta high   smallest inflows
B     all capacities/speeds high; beta high      largest outflows / releases
C     all capacities/speeds high; beta low       largest inflows
D     all capacities/speeds low; beta low        smallest outflows / releases
====  ====================================  ==========================

Lower bound:  n+ = n_lo + inflow(x_lo; A) - phi(x_lo; B),  q+ = q_lo + d_lo - r(x_lo; B)
Upper bound:  n+ = n_hi + inflow(x_hi; C) - phi(x_hi; D),  q+ = q_hi + d_hi - r(x_hi; D)

The metering input u is treated as known (open-loop sequence). For a
feedback law, bound u itself first (e.g. evaluate the law on the box).
"""
from __future__ import annotations

import numpy as np

from .ctm import flows
from .network import Network, ParamBox, Params


def corners(box: ParamBox) -> dict[str, Params]:
    lo, hi = box.lo, box.hi
    caps_lo = dict(v=lo.v, w=lo.w, Fs=lo.Fs, Fr=lo.Fr, F_in=lo.F_in, F_out=lo.F_out)
    caps_hi = dict(v=hi.v, w=hi.w, Fs=hi.Fs, Fr=hi.Fr, F_in=hi.F_in, F_out=hi.F_out)
    return {
        "A": Params(beta=hi.beta, **caps_lo),
        "B": Params(beta=hi.beta, **caps_hi),
        "C": Params(beta=lo.beta, **caps_hi),
        "D": Params(beta=lo.beta, **caps_lo),
    }


def embed_step(net: Network, x_lo: np.ndarray, x_hi: np.ndarray, box: ParamBox,
               u: np.ndarray, d_lo: tuple[np.ndarray, float], d_hi: tuple[np.ndarray, float],
               _corners: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One step of the embedding system. ``d_lo``/``d_hi`` = (ramp arrivals, upstream arrivals)."""
    c = _corners or corners(box)
    n_lo, q_lo, qu_lo = net.split(x_lo)
    n_hi, q_hi, qu_hi = net.split(x_hi)
    dr_lo, du_lo = d_lo
    dr_hi, du_hi = d_hi

    fA, fB = flows(net, x_lo, c["A"], u), flows(net, x_lo, c["B"], u)
    fC, fD = flows(net, x_hi, c["C"], u), flows(net, x_hi, c["D"], u)

    ramp = net.has_ramp
    n_lo_next = n_lo + fA.inflow - fB.phi
    q_lo_next = q_lo + np.where(ramp, dr_lo, 0.0) - fB.r
    qu_lo_next = qu_lo + du_lo - fB.g_up

    n_hi_next = n_hi + fC.inflow - fD.phi
    q_hi_next = q_hi + np.where(ramp, dr_hi, 0.0) - fD.r
    qu_hi_next = qu_hi + du_hi - fD.g_up

    lo = net.join(n_lo_next, q_lo_next, qu_lo_next)
    hi = net.join(n_hi_next, q_hi_next, qu_hi_next)
    # Clipping to the physical range keeps the bounds sound and tighter.
    phys_hi = net.join(net.n_jam, np.full(net.n_cells, np.inf), np.inf)
    lo = np.clip(lo, 0.0, phys_hi)
    hi = np.clip(hi, 0.0, phys_hi)
    return lo, hi


def reach_tube(net: Network, x0_lo: np.ndarray, x0_hi: np.ndarray, box: ParamBox,
               u_seq: np.ndarray, d_lo_seq, d_hi_seq) -> tuple[np.ndarray, np.ndarray]:
    """Propagate the embedding over a horizon.

    ``u_seq``: (H, N) metering rates. ``d_lo_seq``/``d_hi_seq``: sequences of
    (ramp arrivals (N,), upstream arrivals) of length H.
    Returns arrays (H+1, nx) of lower and upper bounds.
    """
    box.check_monotone()
    c = corners(box)
    H = len(u_seq)
    lo = np.empty((H + 1, net.nx))
    hi = np.empty((H + 1, net.nx))
    lo[0], hi[0] = x0_lo, x0_hi
    for k in range(H):
        lo[k + 1], hi[k + 1] = embed_step(net, lo[k], hi[k], box, u_seq[k],
                                          d_lo_seq[k], d_hi_seq[k], _corners=c)
    return lo, hi
