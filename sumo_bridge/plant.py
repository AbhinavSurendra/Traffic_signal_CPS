"""Run the group's controllers on a SUMO microsimulation instead of the CTM.

The controllers are unchanged. Each second:
  1. SUMO vehicle positions are binned into the ten 15 m cells of each road, giving the
     same density vector the CTM exposes; vehicles SUMO could not yet insert form the
     entry (source) queue.
  2. These overwrite the state of a CTMIntersection "shell", so ``policy.act(shell)``
     sees exactly the observation format it was trained or tuned on.
  3. The request goes through the group's own SignalController (same 8-40 s greens,
     3 s yellow, 2 s all-red and legality rules); the phase it serves during the second
     is written to the SUMO traffic light.
  4. Arrivals are the Poisson draws the CTM would make for the same seed, so a SUMO run
     and a CTM run with the same seed see identical arrival counts.
Cost matches the CTM's: vehicle-seconds on the two approach roads plus the entry queues.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from traffic_cps.core import CTMIntersection, Phase, TrafficConfig
from .network import build, sumo_binary

APPROACH_EDGES = ("A_in", "B_in")
ROUTES = ("rA", "rB")


def tls_state(phase: Phase, link_approach: list[int]) -> str:
    """SUMO signal string for one automaton phase; one character per controlled link."""
    green = {Phase.A_GREEN: 0, Phase.B_GREEN: 1}.get(phase)
    yellow = {Phase.A_YELLOW: 0, Phase.B_YELLOW: 1}.get(phase)
    return "".join("G" if a == green else "y" if a == yellow else "r" for a in link_approach)


@dataclass
class EpisodeResult:
    policy: str
    seed: int
    profile: str
    vehicle_seconds: float
    arrivals: int
    departures: int
    switches: int
    max_entry_queue: int
    trace: list = field(default_factory=list, repr=False)


class SumoIntersection:
    def __init__(self, work_dir: Path, cfg: TrafficConfig | None = None, gui: bool = False,
                 tau: float = 1.3, label: str = "cps", gui_delay_ms: int = 100):
        self.cfg = cfg or TrafficConfig()
        self.sumocfg = build(Path(work_dir), self.cfg, tau=tau)
        self.gui, self.label, self.gui_delay_ms = gui, label, gui_delay_ms
        self.conn = None

    def _start(self):
        import traci  # imported lazily: the rest of the repository does not need SUMO
        binary = sumo_binary("sumo-gui" if self.gui else "sumo")
        cmd = [binary, "-c", str(self.sumocfg), "--seed", "0"]
        if self.gui:
            cmd += ["--start", "--delay", str(self.gui_delay_ms)]
        traci.start(cmd, label=self.label)
        self.conn = traci.getConnection(self.label)
        links = self.conn.trafficlight.getControlledLinks("C")
        self.link_approach = [0 if lk[0][0].startswith("A_in") else 1 for lk in links]

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    # ---- SUMO state in CTM terms ----
    def pending(self) -> np.ndarray:
        q = np.zeros(2)
        for v in self.conn.simulation.getPendingVehicles():
            q[0 if v.startswith("A") else 1] += 1
        return q

    def densities(self) -> np.ndarray:
        cfg = self.cfg
        rho = np.zeros((2, cfg.n_cells))
        for k, edge in enumerate(APPROACH_EDGES):
            for v in self.conn.edge.getLastStepVehicleIDs(edge):
                cell = min(int(self.conn.vehicle.getLanePosition(v) // cfg.dx), cfg.n_cells - 1)
                rho[k, cell] += 1.0 / cfg.dx
        # Binning whole vehicles into 15 m cells can exceed jam density by part of a vehicle.
        return np.minimum(rho, cfg.jam_density)

    def road_counts(self) -> np.ndarray:
        return np.array([self.conn.edge.getLastStepVehicleNumber(e) for e in APPROACH_EDGES], dtype=float)

    # ---- one closed-loop episode ----
    def run(self, policy, policy_name: str, seed: int, profile: str = "variable", demand=None,
            horizon: int | None = None, keep_trace: bool = False) -> EpisodeResult:
        cfg = self.cfg
        H = horizon or cfg.horizon
        self._start()
        shell = CTMIntersection(cfg)
        shell.reset(seed=seed, profile=profile, demand=demand)  # same RNG stream as a CTM run
        vs, switches, maxq, n, trace = 0.0, 0, 0, [0, 0], []
        try:
            for t in range(H):
                shell.density, shell.source_queue, shell.t = self.densities(), self.pending(), t
                in_system = float(self.road_counts().sum() + shell.source_queue.sum())
                vs += in_system * cfg.dt
                maxq = max(maxq, int(shell.source_queue.max()))
                action = int(policy.act(shell))
                switches += action
                rate = shell.arrival_intensity()           # drawn exactly as CTMIntersection.step does
                arr = (shell.rng.poisson(rate * cfg.dt) if cfg.stochastic_arrivals
                       else np.floor(rate * cfg.dt)).astype(int)
                _, active = shell.signal.step(action)
                for k in range(2):
                    for _ in range(arr[k]):
                        self.conn.vehicle.add(f"{'AB'[k]}{n[k]}", ROUTES[k], typeID="car", depart="now",
                                              departLane="first", departPos="base", departSpeed="max")
                        n[k] += 1
                self.conn.trafficlight.setRedYellowGreenState("C", tls_state(active, self.link_approach))
                if keep_trace:
                    road = self.cfg.n_cells * self.cfg.dx
                    pos = {v: (k, road - self.conn.vehicle.getLanePosition(v))   # metres to the stop line
                           for k, e in enumerate(APPROACH_EDGES) for v in self.conn.edge.getLastStepVehicleIDs(e)}
                    trace.append(dict(t=t, phase=int(active), density=shell.density.copy(),
                                      queue=shell.source_queue.copy(), in_system=in_system, action=action,
                                      positions=pos))
                self.conn.simulationStep()
            left = n[0] + n[1] - int(self.road_counts().sum() + self.pending().sum())
        finally:
            self.close()
        return EpisodeResult(policy_name, seed, profile, vs, n[0] + n[1], left, switches, maxq, trace)
