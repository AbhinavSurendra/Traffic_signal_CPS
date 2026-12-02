"""Freeway line network: geometry, nominal parameters, and parameter boxes.

Units used everywhere inside the package
----------------------------------------
* time step ``dt`` (hours in configs, seconds in docs)
* vehicles ``n_i`` in cell i, vehicles ``q_i`` queued on the on-ramp of cell i
* flows in vehicles per time step

Physical units (mph, veh/h/lane, veh/mi/lane) appear only in YAML configs and
are converted in :meth:`Network.from_config`.

State vector layout (length 2N + 1)::

    x = [ n_0 .. n_{N-1} | q_0 .. q_{N-1} | q_up ]

``q_i`` is the on-ramp queue that merges into cell i (identically 0 where
there is no ramp); ``q_up`` is the upstream mainline queue feeding cell 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class Params:
    """Model parameters that may be uncertain. All arrays have length N.

    ``Fs`` (sending capacity) and ``Fr`` (receiving capacity) are the same
    physical capacity; they are kept separate ("lifted") so that every flow
    is monotone in every parameter, which the embedding relies on.
    """

    v: np.ndarray       # free-flow speed as fraction of a cell per step (vf*dt/L)
    w: np.ndarray       # congestion wave speed as fraction of a cell per step
    Fs: np.ndarray      # sending capacity, veh/step
    Fr: np.ndarray      # receiving capacity, veh/step
    beta: np.ndarray    # off-ramp split at the downstream end of cell i (beta[-1] unused)
    F_in: float         # capacity of the upstream mainline entrance, veh/step
    F_out: float        # downstream discharge capacity, veh/step

    def with_(self, **kw) -> Params:
        return replace(self, **kw)

    def scaled_capacity(self, cell: int, factor: float) -> Params:
        """Return a copy with the capacity of one cell scaled (e.g. an incident)."""
        Fs, Fr = self.Fs.copy(), self.Fr.copy()
        Fs[cell] *= factor
        Fr[cell] *= factor
        return replace(self, Fs=Fs, Fr=Fr)


@dataclass(frozen=True)
class ParamBox:
    """Interval [lo, hi] for every parameter (component-wise)."""

    lo: Params
    hi: Params

    @staticmethod
    def around(p: Params, rel: float, beta_abs: float = 0.0) -> ParamBox:
        """Symmetric relative box around nominal ``p`` (beta gets an absolute width)."""
        def lo(a):
            return a * (1 - rel)

        def hi(a):
            return a * (1 + rel)

        return ParamBox(
            lo=Params(lo(p.v), lo(p.w), lo(p.Fs), lo(p.Fr),
                      np.clip(p.beta - beta_abs, 0, 0.99), lo(p.F_in), lo(p.F_out)),
            hi=Params(hi(p.v), hi(p.w), hi(p.Fs), hi(p.Fr),
                      np.clip(p.beta + beta_abs, 0, 0.99), hi(p.F_in), hi(p.F_out)),
        )

    def sample(self, rng: np.random.Generator, tie_capacity: bool = True) -> Params:
        """Draw a parameter vector uniformly from the box.

        With ``tie_capacity`` the sample is physically consistent (Fs == Fr),
        which requires the Fs and Fr intervals to overlap.
        """
        u = lambda a, b: a + (b - a) * rng.random(np.shape(a))  # noqa: E731
        if tie_capacity:
            F = u(np.maximum(self.lo.Fs, self.lo.Fr), np.minimum(self.hi.Fs, self.hi.Fr))
            Fs, Fr = F, F.copy()
        else:
            Fs, Fr = u(self.lo.Fs, self.hi.Fs), u(self.lo.Fr, self.hi.Fr)
        return Params(u(self.lo.v, self.hi.v), u(self.lo.w, self.hi.w), Fs, Fr,
                      u(self.lo.beta, self.hi.beta), float(u(self.lo.F_in, self.hi.F_in)),
                      float(u(self.lo.F_out, self.hi.F_out)))

    def check_monotone(self) -> None:
        """The CTM step is monotone in the state only if v + w <= 1 and beta < 1."""
        if np.any(self.hi.v + self.hi.w > 1.0 + 1e-12):
            raise ValueError("Embedding needs v_hi + w_hi <= 1 in every cell; reduce dt.")
        if np.any(self.hi.beta >= 1.0):
            raise ValueError("beta must stay below 1.")


@dataclass(frozen=True)
class Network:
    """A line freeway with on-ramps (merging into a cell) and off-ramps (end of a cell)."""

    n_cells: int
    dt_h: float
    length_mi: np.ndarray
    lanes: np.ndarray
    n_jam: np.ndarray            # jam vehicles per cell
    nominal: Params
    has_ramp: np.ndarray         # bool, on-ramp merging into cell i
    ramp_storage: np.ndarray     # veh; np.inf where there is no ramp
    ramp_capacity: np.ndarray    # physical ramp discharge, veh/step (0 where no ramp)
    capacity_drop: float = 0.0   # plant only: discharge of a congested cell is reduced by this fraction
    name: str = "network"
    meta: dict = field(default_factory=dict)

    # ---- state layout -------------------------------------------------
    @property
    def nx(self) -> int:
        return 2 * self.n_cells + 1

    def split(self, x: np.ndarray):
        N = self.n_cells
        return x[:N], x[N:2 * N], x[2 * N]

    def join(self, n, q, q_up) -> np.ndarray:
        return np.concatenate([np.asarray(n, float), np.asarray(q, float), [float(q_up)]])

    def zero_state(self) -> np.ndarray:
        return np.zeros(self.nx)

    @property
    def n_crit(self) -> np.ndarray:
        """Critical vehicles per cell (peak of the triangular fundamental diagram)."""
        return self.nominal.Fs / self.nominal.v

    @property
    def ramp_cells(self) -> np.ndarray:
        return np.flatnonzero(self.has_ramp)

    def vph(self, veh_per_step):
        return np.asarray(veh_per_step) / self.dt_h

    def per_step(self, vph):
        return np.asarray(vph, float) * self.dt_h

    # ---- construction -------------------------------------------------
    @staticmethod
    def from_config(cfg: dict | str | Path) -> Network:
        if not isinstance(cfg, dict):
            cfg = yaml.safe_load(Path(cfg).read_text())
        dt_h = cfg["dt_s"] / 3600.0
        cells = cfg["cells"]
        N = len(cells)
        L = np.array([c["length_mi"] for c in cells], float)
        lanes = np.array([c["lanes"] for c in cells], float)
        vf = np.array([c.get("vf_mph", cfg["defaults"]["vf_mph"]) for c in cells], float)
        cap_pl = np.array([c.get("capacity_vphpl", cfg["defaults"]["capacity_vphpl"]) for c in cells], float)
        jam_pl = np.array([c.get("jam_vpmpl", cfg["defaults"]["jam_vpmpl"]) for c in cells], float)

        cap = cap_pl * lanes                       # veh/h
        k_jam = jam_pl * lanes                     # veh/mi
        k_c = cap / vf                             # veh/mi
        wc = cap / (k_jam - k_c)                   # mph, triangular FD
        v = vf * dt_h / L
        w = wc * dt_h / L
        F = cap * dt_h
        n_jam = k_jam * L
        beta = np.array([c.get("offramp_split", 0.0) for c in cells], float)

        has_ramp = np.array([c.get("onramp") is not None for c in cells])
        storage = np.array([c["onramp"]["storage_veh"] if c.get("onramp") else np.inf for c in cells], float)
        rcap = np.array([c["onramp"]["capacity_vph"] * dt_h if c.get("onramp") else 0.0
                         for c in cells], float)

        nominal = Params(v=v, w=w, Fs=F.copy(), Fr=F.copy(), beta=beta,
                         F_in=float(cfg.get("upstream_capacity_vph", cap[0]) * dt_h),
                         F_out=float(cfg.get("downstream_capacity_vph", cap[-1]) * dt_h))
        net = Network(n_cells=N, dt_h=dt_h, length_mi=L, lanes=lanes, n_jam=n_jam,
                      nominal=nominal, has_ramp=has_ramp, ramp_storage=storage,
                      ramp_capacity=rcap, capacity_drop=float(cfg.get("capacity_drop", 0.0)),
                      name=cfg.get("name", "network"), meta=cfg)
        if np.any(v + w > 1.0):
            raise ValueError(f"CFL violated (v + w > 1): reduce dt_s. v={v}, w={w}")
        return net
