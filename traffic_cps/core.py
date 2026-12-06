"""Conservative two-approach LWR/CTM traffic model and timed signal automaton.

Traffic is one lane per approach. Each approach has n_cells finite-volume
cells. An external (unbounded) source queue prevents artificial loss when the
first cell reaches jam density. Outflow leaves the modeled system. Service is
controlled by mutually exclusive signal phases with fixed yellow/all-red.

Units: seconds, meters, vehicles; densities in vehicles/meter/lane; rates veh/s.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum
import copy
import numpy as np


def receiving_flux(cfg, rho):
    return np.minimum(cfg.capacity, cfg.wave_speed * (cfg.jam_density - rho))


def sending_flux(cfg, rho):
    return np.minimum(cfg.capacity, cfg.free_speed * rho)


class Phase(IntEnum):
    A_GREEN = 0
    A_YELLOW = 1
    CLEAR_TO_B = 2
    B_GREEN = 3
    B_YELLOW = 4
    CLEAR_TO_A = 5


@dataclass(frozen=True)
class TrafficConfig:
    n_cells: int = 10
    dx: float = 15.0
    dt: float = 1.0
    free_speed: float = 15.0
    wave_speed: float = 5.0
    jam_density: float = 0.15
    saturation_rate: float = 0.56
    green_min: int = 8
    green_max: int = 40
    yellow: int = 3
    all_red: int = 2
    horizon: int = 300
    boundary_queue_limit: float = 45.0
    stochastic_arrivals: bool = True
    # The DQN observation includes the true current Poisson intensity, which the
    # baselines do not use. False zeroes those two features (same input size, so
    # checkpoints stay loadable) for an information-parity ablation.
    observe_rates: bool = True

    def __post_init__(self):
        if not (0 < self.dt and 0 < self.dx and 0 < self.free_speed and
                0 < self.wave_speed and 0 < self.jam_density):
            raise ValueError("Road discretization/flow parameters must be positive")
        if self.dt * max(self.free_speed, self.wave_speed) > self.dx + 1e-12:
            raise ValueError("CTM violates CFL: dt * max(v,w) <= dx")
        if not (0 < self.green_min < self.green_max and
                self.yellow >= 1 and self.all_red >= 1):
            raise ValueError("Illegal phase durations")
        fundamental_capacity = (self.free_speed * self.wave_speed * self.jam_density
                                / (self.free_speed + self.wave_speed))
        if self.saturation_rate > fundamental_capacity + 1e-9:
            raise ValueError("Saturation must not exceed fundamental-diagram capacity")

    @property
    def capacity(self):
        return self.free_speed * self.wave_speed * self.jam_density / (self.free_speed + self.wave_speed)

    @property
    def critical_density(self):
        return self.capacity / self.free_speed


@dataclass
class SignalController:
    config: TrafficConfig
    phase: Phase = Phase.A_GREEN
    elapsed: int = 0
    last_served: Phase = Phase.A_GREEN

    @property
    def green_approach(self):
        if self.phase == Phase.A_GREEN:
            return 0
        if self.phase == Phase.B_GREEN:
            return 1
        return None

    def legal_actions(self):
        """Boolean mask [keep, request-switch], where 1 means allowed."""
        if self.green_approach is None:
            return np.array([True, False], dtype=bool)
        if self.elapsed < self.config.green_min:
            return np.array([True, False], dtype=bool)
        if self.elapsed >= self.config.green_max:
            return np.array([False, True], dtype=bool)
        return np.array([True, True], dtype=bool)

    def step(self, action: int):
        """One simulation interval; transitions at boundaries, no yellow service."""
        if action not in (0, 1):
            raise ValueError("Action must be 0 (keep), 1 (switch)")
        legal = self.legal_actions()
        if not legal[action]:
            raise ValueError(f"Illegal signal request {action} at {self.phase}/{self.elapsed}")
        if self.phase == Phase.A_GREEN and action == 1:
            self.phase, self.elapsed = Phase.A_YELLOW, 0
        elif self.phase == Phase.B_GREEN and action == 1:
            self.phase, self.elapsed = Phase.B_YELLOW, 0

        served = self.green_approach
        active_phase = self.phase  # phase applied during this interval
        self.elapsed += 1
        if self.phase == Phase.A_YELLOW and self.elapsed >= self.config.yellow:
            self.phase, self.elapsed = Phase.CLEAR_TO_B, 0
        elif self.phase == Phase.B_YELLOW and self.elapsed >= self.config.yellow:
            self.phase, self.elapsed = Phase.CLEAR_TO_A, 0
        elif self.phase == Phase.CLEAR_TO_B and self.elapsed >= self.config.all_red:
            self.phase, self.elapsed, self.last_served = Phase.B_GREEN, 0, Phase.B_GREEN
        elif self.phase == Phase.CLEAR_TO_A and self.elapsed >= self.config.all_red:
            self.phase, self.elapsed, self.last_served = Phase.A_GREEN, 0, Phase.A_GREEN
        return served, active_phase


PLATOON_DEFAULTS = dict(burst=1.0, cycle=60.0, mu_up=0.5)


class CTMIntersection:
    def __init__(self, cfg: TrafficConfig | None = None):
        self.cfg = cfg or TrafficConfig()
        self.rng = np.random.default_rng(0)
        self.reset(0)

    def reset(self, seed=0, demand=None, profile=None, initial_density=None, platoon=None):
        """Start an episode.

        profile "platoon" (Dec 2026 regime study): arrivals come from an upstream
        fixed-time signal. A fraction ``burst`` of each approach's mean rate arrives in
        platoons at rate ``mu_up`` during the upstream green, once per ``cycle`` seconds,
        with a random offset per approach; the rest arrives uniformly. Arrivals are
        Poisson with that intensity, and the mean rate is unchanged. Controllers and
        planners see only the mean rate (``demand_rate``); platoons are visible only as
        vehicles on the road. Other profiles are unchanged.
        """
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.density = np.zeros((2, self.cfg.n_cells), dtype=np.float64)
        if initial_density is not None:
            arr = np.array(initial_density, dtype=float)
            if arr.shape != self.density.shape or np.min(arr) < 0 or np.max(arr) > self.cfg.jam_density:
                raise ValueError("Invalid initial density")
            self.density[...] = arr
        self.source_queue = np.zeros(2, dtype=np.float64)
        self.signal = SignalController(self.cfg)
        self.cumulative_arrivals = np.zeros(2)
        self.cumulative_departures = np.zeros(2)
        self.total_vehicle_seconds = 0.
        self.violations = 0
        if demand is None:
            self.base_demand = self.rng.uniform(0.18, 0.29, size=2)
        else:
            self.base_demand = np.asarray(demand, dtype=float).copy()
            if self.base_demand.shape != (2,) or np.min(self.base_demand) < 0:
                raise ValueError("Demand must be length 2 nonnegative rates")
        self.profile = profile or "variable"
        self.platoon = None
        if self.profile == "platoon":
            p = dict(PLATOON_DEFAULTS, **(platoon or {}))
            if not (0 <= p["burst"] <= 1 and p["cycle"] > 0 and p["mu_up"] > 0):
                raise ValueError("Invalid platoon parameters")
            if np.max(self.base_demand) > p["mu_up"]:
                raise ValueError("Platoon profile needs mean rate <= upstream discharge rate mu_up")
            p["offset"] = self.rng.uniform(0., p["cycle"], size=2)
            self.platoon = p
        elif platoon is not None:
            raise ValueError("platoon parameters given for a non-platoon profile")
        self.signal_history = []
        return self.observation()

    def demand_rate(self, t=None):
        """Rate visible to the agent; temporal profile is exogenous and bounded.

        ``t`` (time step) defaults to the current step; planners use it to query the
        mean-rate profile, never the random arrival realizations.
        """
        x = (self.t if t is None else t) * self.cfg.dt
        if self.profile in ("constant", "platoon"):
            return self.base_demand.copy()
        if self.profile == "wave":
            return np.maximum(0.03, self.base_demand * (1.0 + 0.50 * np.sin(x / 38.0 + np.array([0., 2.3]))))
        # Variable high/low blocks, shifted between competing approaches.
        bias = 0.085 if int(x // 60) % 2 == 0 else -0.07
        rates = self.base_demand + np.array([bias, -bias])
        return np.maximum(0.04, rates)

    def arrival_intensity(self, t=None):
        """Poisson intensity of the arrivals; equals demand_rate except for the platoon profile."""
        if self.profile != "platoon":
            return self.demand_rate(t)
        p = self.platoon
        x = (self.t if t is None else t) * self.cfg.dt
        on = np.mod(x + p["offset"], p["cycle"]) < p["cycle"] * self.base_demand / p["mu_up"]
        return (1. - p["burst"]) * self.base_demand + p["burst"] * p["mu_up"] * on

    def receive(self, rho):
        return receiving_flux(self.cfg, rho)

    def send(self, rho):
        return sending_flux(self.cfg, rho)

    @property
    def road_vehicle_count(self):
        return self.density.sum(axis=1) * self.cfg.dx

    @property
    def total_vehicle_count(self):
        return float(np.sum(self.road_vehicle_count + self.source_queue))

    @property
    def congested_vehicle_count(self):
        return (np.maximum(self.density - self.cfg.critical_density, 0).sum(axis=1)
                * self.cfg.dx + self.source_queue)

    def observation(self):
        cfg = self.cfg
        phase_oh = np.eye(6, dtype=np.float32)[int(self.signal.phase)]
        # Include full spatial density, external queue, arrivals, phase, and clock.
        obs = np.concatenate([
            (self.density / cfg.jam_density).flatten(),
            np.clip(self.source_queue / cfg.boundary_queue_limit, 0., 3.),
            (self.demand_rate() / cfg.saturation_rate if cfg.observe_rates else np.zeros(2)),
            phase_oh,
            [self.signal.elapsed / cfg.green_max],
        ]).astype(np.float32)
        return obs

    @property
    def observation_dim(self):
        return 2 * self.cfg.n_cells + 2 + 2 + 6 + 1

    def step(self, action: int):
        cfg = self.cfg
        before = self.total_vehicle_count
        vehicles_in = self.road_vehicle_count.copy()
        q_before = self.source_queue.copy()
        phase_before = self.signal.phase
        clock_before = self.signal.elapsed
        legal_before = self.signal.legal_actions().copy()
        rate = self.arrival_intensity()
        arrivals = (self.rng.poisson(rate * cfg.dt).astype(float)
                    if cfg.stochastic_arrivals else rate * cfg.dt)
        served, active_phase = self.signal.step(action)
        flow = np.zeros((2, cfg.n_cells + 1), dtype=float)
        for approach in range(2):
            # Source queue receives vehicles before admission, so no loss at jam.
            available = (self.source_queue[approach] + arrivals[approach]) / cfg.dt
            flow[approach, 0] = min(available, self.receive(self.density[approach, 0]))
            for j in range(cfg.n_cells - 1):
                flow[approach, j+1] = min(self.send(self.density[approach, j]),
                                          self.receive(self.density[approach, j+1]))
            flow[approach, -1] = (
                min(self.send(self.density[approach, -1]), cfg.saturation_rate)
                if served == approach else 0.
            )
        # One flux vector at every interface: conservative update.
        self.source_queue += arrivals - flow[:, 0] * cfg.dt
        self.density += cfg.dt / cfg.dx * (flow[:, :-1] - flow[:, 1:])
        if self.source_queue.min() < -1e-8 or self.density.min() < -1e-8 or self.density.max() > cfg.jam_density + 1e-8:
            raise RuntimeError("CTM nonnegativity/jam invariant violated")
        self.density = np.clip(self.density, 0., cfg.jam_density)
        self.source_queue = np.maximum(0., self.source_queue)
        self.cumulative_arrivals += arrivals
        self.cumulative_departures += flow[:, -1] * cfg.dt
        self.t += 1
        # Occupancy includes vehicles in transit and the source queues.
        self.total_vehicle_seconds += before * cfg.dt
        after = self.total_vehicle_count
        conservation_error = after - (before + arrivals.sum() - flow[:, -1].sum() * cfg.dt)
        if abs(conservation_error) > 1e-7:
            raise RuntimeError(f"Vehicle conservation violated: {conservation_error}")
        spill = bool(np.max(self.source_queue) > cfg.boundary_queue_limit)
        self.violations += int(spill)
        info = {
            "t": self.t * cfg.dt,
            "phase": int(active_phase), "phase_before": int(phase_before),
            "clock_before": clock_before, "legal_actions_before": legal_before,
            "green": -1 if served is None else served,
            "arrivals": arrivals, "departures": flow[:, -1] * cfg.dt,
            "road_count": self.road_vehicle_count.copy(),
            "source_queue": self.source_queue.copy(),
            "congested_count": self.congested_vehicle_count.copy(),
            "vehicle_seconds": before * cfg.dt,
            "total_vehicle_count": after, "spillback": spill,
            "mass_error": conservation_error,
            "rates": rate.copy(),
            "action": action,
        }
        self.signal_history.append(info)
        reward = -before * cfg.dt / 50.0
        truncated = self.t >= cfg.horizon
        return self.observation(), float(reward), truncated, info

    def clone(self):
        return copy.deepcopy(self)
