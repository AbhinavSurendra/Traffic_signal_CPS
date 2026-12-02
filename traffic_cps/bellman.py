"""Independent reduced queue-model finite-horizon Bellman policy.

This is NOT an exact solution of the full CTM MDP: it is an explicitly
identified aggregated two-queue fluid model with its own clearance dynamics.
Physical units and clearance constraints match the CTM reference as closely as
possible. External arrivals are deterministic constant rates in this solver.

Queue resolution. ``bin_width=None`` (default) keeps queues exact; states are
memoized after rounding to 1e-9 vehicles, which only removes floating-point
noise. The original snapshot (outputs/final, Dec 2026) used ``bin_width=1.0``:
queues were rounded to whole vehicles after every 2 s step. Because the
per-step arrivals (0.44 and 0.50 vehicles) are below half a vehicle or exactly
half (numpy rounds half to even), that rounding erased red-phase arrivals: a
red queue at an even count never grew. ``ReducedConfig(bin_width=1.0)``
reproduces the stored map for comparison.
"""
from __future__ import annotations
from functools import lru_cache
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ReducedConfig:
    lam_a: float = .22
    lam_b: float = .25
    mu: float = .56
    dt: float = 2.0
    green_min: int = 4  # time steps, i.e., 8 sec
    green_max: int = 20 # time steps, i.e., 40 sec
    clearance: int = 3 # aggregated 6 sec incl yellow+all red
    bin_width: float | None = None  # None: exact queues; 1.0 reproduces the original snapshot


class BellmanSwitch:
    def __init__(self, cfg: ReducedConfig | None=None, horizon=12):
        self.cfg=cfg or ReducedConfig()
        self.horizon=int(horizon)
        self._value=self._create_solver()

    def quantize(self, q):
        """Reduced-model queue state after a step (exact unless bin_width is set)."""
        if self.cfg.bin_width is None:
            return np.round(np.asarray(q, dtype=float), 9)
        return np.rint(np.asarray(q, dtype=float)/self.cfg.bin_width)*self.cfg.bin_width

    def _create_solver(self):
        cfg=self.cfg
        @lru_cache(maxsize=2_000_000)
        def val(h, qa, qb, phase, age):
            if h <= 0:
                return 0.
            q=np.array([qa,qb],dtype=float)
            allowed=(0,1) if age>=cfg.green_min and age<cfg.green_max and phase<2 else (1,) if age>=cfg.green_max and phase<2 else (0,)
            best=float('inf')
            for a in allowed:
                cost,nextq,newphase,newage=self.one_step(q,phase,age,a)
                nb=self.quantize(nextq)
                z=cost+val(h-1,float(nb[0]),float(nb[1]),newphase,newage)
                best=min(best,z)
            return best
        return val

    def one_step(self,q,phase,age,a):
        cfg=self.cfg
        if phase<2 and a==1:
            newphase=2 + (1-phase) # clearance into the opposite green
            newage=cfg.clearance
        elif phase>=2:
            newphase,newage=phase,age
        else:
            newphase,newage=phase,age
        service=np.zeros(2)
        if newphase<2:
            service[newphase]=min(cfg.mu*cfg.dt,q[newphase]+[cfg.lam_a,cfg.lam_b][newphase]*cfg.dt)
            afterphase=newphase
            afterage=min(cfg.green_max,newage+1)
        else:
            afterage=newage-1
            afterphase=(newphase-2) if afterage<=0 else newphase
            if afterage<=0:
                afterage=0
        arrivals=np.array([cfg.lam_a,cfg.lam_b])*cfg.dt
        nextq=np.maximum(0.,q+arrivals-service)
        # Rectangle approximation of vehicle-seconds from pre-step queue.
        stagecost=cfg.dt*sum(q)
        return stagecost,nextq,afterphase,afterage

    def delta(self, qa, qb, phase=0, age=10, horizon=None):
        """Q_switch - Q_keep, <0 favors switch. Only valid at legal decision states."""
        cfg=self.cfg
        h=self.horizon if horizon is None else int(horizon)
        if phase>=2 or age<cfg.green_min or age>=cfg.green_max:
            raise ValueError("Need active green with BOTH legal choices")
        q=np.array([qa,qb], dtype=float)
        vals=[]
        for action in (0,1):
            cost,qp,p,agep=self.one_step(q,phase,age,action)
            n=self.quantize(qp)
            vals.append(cost+self._value(h-1,float(n[0]),float(n[1]),p,agep))
        return vals[1]-vals[0]

    def clear_cache(self):
        self._value.cache_clear()
