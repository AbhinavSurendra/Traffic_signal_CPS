"""Set-membership estimation built on the embedding.

* :class:`IntervalStateEstimator` keeps a box [x_lo, x_hi] that provably
  contains the true state: predict with the embedding, then intersect with
  the measurement intervals [y - eps, y + eps].
* :func:`refine_parameter` shrinks one (network-wide) parameter interval by
  falsification: split it into sub-intervals and discard every sub-interval
  whose one-step prediction cannot explain the measurement. Sound because the
  embedding over-approximates the reachable set.

This is a simple, generic version. Li & Savla (arXiv 2308.05265) identify
free-flow parameters in finite time by exploiting the structure of the CTM;
reproducing that is part of deliverable D1 (see DELIVERABLES.md).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .embedding import embed_step
from .network import Network, ParamBox


class InconsistentMeasurement(RuntimeError):
    """The measurement lies outside the predicted set: the model or the box is wrong."""


class IntervalStateEstimator:
    def __init__(self, net: Network, box: ParamBox, x0_lo, x0_hi, sensor_cells,
                 eps_n: float, queues_measured: bool = True, eps_q: float = 0.0):
        self.net, self.box = net, box
        self.lo, self.hi = np.array(x0_lo, float), np.array(x0_hi, float)
        self.sensor_cells = np.asarray(sensor_cells, int)
        self.eps_n, self.eps_q = eps_n, eps_q
        self.queues_measured = queues_measured

    def predict(self, u, d_lo, d_hi) -> None:
        self.box.check_monotone()
        self.lo, self.hi = embed_step(self.net, self.lo, self.hi, self.box, u, d_lo, d_hi)

    def update(self, y_n: np.ndarray, y_q: np.ndarray | None = None) -> None:
        """``y_n``: measured vehicles at ``sensor_cells``; ``y_q``: ramp queues (length N)."""
        N = self.net.n_cells
        idx = self.sensor_cells
        self.lo[idx] = np.maximum(self.lo[idx], y_n - self.eps_n)
        self.hi[idx] = np.minimum(self.hi[idx], y_n + self.eps_n)
        if self.queues_measured and y_q is not None:
            r = self.net.ramp_cells
            self.lo[N + r] = np.maximum(self.lo[N + r], y_q[r] - self.eps_q)
            self.hi[N + r] = np.minimum(self.hi[N + r], y_q[r] + self.eps_q)
        if np.any(self.lo > self.hi + 1e-9):
            raise InconsistentMeasurement("empty state set: widen the parameter box or eps")

    @property
    def midpoint(self) -> np.ndarray:
        return 0.5 * (self.lo + self.hi)


_FIELDS = {"v": ("v",), "w": ("w",), "F": ("Fs", "Fr"), "beta": ("beta",)}


def _with_interval(box: ParamBox, name: str, a: float, b: float) -> ParamBox:
    lo, hi = box.lo, box.hi
    for f in _FIELDS[name]:
        shape = np.shape(getattr(lo, f))
        lo = replace(lo, **{f: np.full(shape, a)})
        hi = replace(hi, **{f: np.full(shape, b)})
    return ParamBox(lo, hi)


def refine_parameter(net: Network, box: ParamBox, name: str, x_lo, x_hi, u, d_lo, d_hi,
                     y_n: np.ndarray, sensor_cells, eps_n: float, splits: int = 8) -> ParamBox:
    """Shrink the interval of a network-wide parameter (``v``, ``w``, ``F`` or ``beta``).

    Assumes the parameter is the same in every cell (homogeneous stretch).
    ``x_lo``/``x_hi`` bound the state *before* the step that produced ``y_n``.
    """
    f0 = _FIELDS[name][0]
    a = float(np.min(getattr(box.lo, f0)))
    b = float(np.max(getattr(box.hi, f0)))
    edges = np.linspace(a, b, splits + 1)
    keep = []
    idx = np.asarray(sensor_cells, int)
    for k in range(splits):
        sub = _with_interval(box, name, edges[k], edges[k + 1])
        lo, hi = embed_step(net, x_lo, x_hi, sub, u, d_lo, d_hi)
        consistent = np.all(lo[idx] <= y_n + eps_n + 1e-9) and np.all(hi[idx] >= y_n - eps_n - 1e-9)
        if consistent:
            keep.append(k)
    if not keep:
        raise InconsistentMeasurement(f"no value of {name} in [{a:.4g}, {b:.4g}] explains the data")
    return _with_interval(box, name, edges[min(keep)], edges[max(keep) + 1])
