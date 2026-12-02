"""A small discrete-time STL evaluator with quantitative (robustness) semantics.

Formulas are evaluated on a trajectory dict, e.g. ``{"n": (T, N), "q": (T, N),
"q_up": (T,), "clear": (T,) bool}``, and return the robustness at every time
step (array of length T). Positive = satisfied with margin, negative = violated.

Bounded temporal operators use *truncated* semantics: windows that run past
the end of the trajectory are cut at the last sample. Choose horizons so that
this does not matter, or ignore the last ``b`` samples.

Robustness over an interval tube
--------------------------------
Each :class:`Atom` declares how it depends on the state: ``mono="dec"`` (the
margin shrinks when vehicles/queues grow) or ``"inc"``. All STL operators
here are monotone in the atom values, so evaluating "dec" atoms on the upper
trajectory and "inc" atoms on the lower one gives a LOWER bound on the
robustness of every trajectory inside [lo, hi]. With the embedding this turns
the spec check under uncertainty into one evaluation (see docs/specs.md).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Traj = dict


class Formula:
    def rho(self, tr: Traj) -> np.ndarray:  # robustness at every time step
        raise NotImplementedError

    def rho_lower(self, lo: Traj, hi: Traj) -> np.ndarray:
        """Lower bound of the robustness over every trajectory between ``lo`` and ``hi``."""
        raise NotImplementedError

    def __and__(self, other):
        return And(self, other)

    def __or__(self, other):
        return Or(self, other)


@dataclass
class Atom(Formula):
    fn: Callable[[Traj], np.ndarray]   # signal whose sign is the truth value
    label: str
    mono: str = "dec"                  # "dec" or "inc" in the state

    def rho(self, tr):
        return np.asarray(self.fn(tr), float)

    def rho_lower(self, lo, hi):
        return self.rho(hi if self.mono == "dec" else lo)


@dataclass
class Flag(Formula):
    """An exogenous boolean signal (e.g. 'incident cleared'), not state-dependent."""
    key: str

    def rho(self, tr):
        return np.where(np.asarray(tr[self.key], bool), np.inf, -np.inf)

    def rho_lower(self, lo, hi):
        return self.rho(hi)


@dataclass
class And(Formula):
    a: Formula
    b: Formula

    def rho(self, tr):
        return np.minimum(self.a.rho(tr), self.b.rho(tr))

    def rho_lower(self, lo, hi):
        return np.minimum(self.a.rho_lower(lo, hi), self.b.rho_lower(lo, hi))


@dataclass
class Or(Formula):
    a: Formula
    b: Formula

    def rho(self, tr):
        return np.maximum(self.a.rho(tr), self.b.rho(tr))

    def rho_lower(self, lo, hi):
        return np.maximum(self.a.rho_lower(lo, hi), self.b.rho_lower(lo, hi))


@dataclass
class Implies(Formula):
    """``flag -> phi`` for an exogenous boolean ``flag``."""
    flag: Flag
    phi: Formula

    def rho(self, tr):
        return np.where(np.asarray(tr[self.flag.key], bool), self.phi.rho(tr), np.inf)

    def rho_lower(self, lo, hi):
        return np.where(np.asarray(hi[self.flag.key], bool), self.phi.rho_lower(lo, hi), np.inf)


def _window(x: np.ndarray, a: int, b: int, op) -> np.ndarray:
    T = len(x)
    out = np.empty(T)
    for t in range(T):
        s, e = min(t + a, T - 1), min(t + b, T - 1)
        out[t] = op(x[s:e + 1])
    return out


@dataclass
class Always(Formula):
    phi: Formula
    a: int = 0
    b: int | None = None   # None = until the end of the trajectory

    def _b(self, T):
        return T if self.b is None else self.b

    def rho(self, tr):
        x = self.phi.rho(tr)
        return _window(x, self.a, self._b(len(x)), np.min)

    def rho_lower(self, lo, hi):
        x = self.phi.rho_lower(lo, hi)
        return _window(x, self.a, self._b(len(x)), np.min)


@dataclass
class Eventually(Formula):
    phi: Formula
    a: int = 0
    b: int | None = None

    def _b(self, T):
        return T if self.b is None else self.b

    def rho(self, tr):
        x = self.phi.rho(tr)
        return _window(x, self.a, self._b(len(x)), np.max)

    def rho_lower(self, lo, hi):
        x = self.phi.rho_lower(lo, hi)
        return _window(x, self.a, self._b(len(x)), np.max)
