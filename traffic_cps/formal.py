"""Exact-real reachable sets for the isolated CTM and its frozen ReLU policy.

Fractions and outward dyadic rounding avoid numerical under-approximation.
This verifies a mathematical abstraction, not IEEE-754 execution or the PDE.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math

from .core import Phase, TrafficConfig


def rational(value):
    if isinstance(value, Fraction):
        return value
    if isinstance(value, str):
        return Fraction(value)
    if not math.isfinite(float(value)):
        raise ValueError("Formal inputs must be finite")
    return Fraction(str(value))


def outward(value, upper, bits=40):
    scale = 1 << bits
    scaled = value * scale
    integer = -((-scaled.numerator) // scaled.denominator) if upper else scaled.numerator // scaled.denominator
    return Fraction(integer, scale)


@dataclass(frozen=True)
class StateBox:
    lo: tuple
    hi: tuple

    def __post_init__(self):
        object.__setattr__(self, "lo", tuple(map(rational, self.lo)))
        object.__setattr__(self, "hi", tuple(map(rational, self.hi)))
        if not self.lo or len(self.lo) != len(self.hi) or any(low > high for low, high in zip(self.lo, self.hi)):
            raise ValueError("Invalid interval box")

    def hull(self, other):
        if len(self.lo) != len(other.lo):
            raise ValueError("Box dimensions differ")
        return StateBox(tuple(map(min, self.lo, other.lo)), tuple(map(max, self.hi, other.hi)))


def validate_config(cfg):
    if cfg.dt != 1 or not isinstance(cfg.n_cells, int) or cfg.n_cells < 1:
        raise ValueError("This verification uses the existing one-second clock and positive cell counts")
    durations = (cfg.green_min, cfg.green_max, cfg.yellow, cfg.all_red)
    if any(not isinstance(value, int) for value in durations):
        raise ValueError("Formal signal clocks require integer durations")
    speed, wave, jam, spacing, step, sat = map(rational, (
        cfg.free_speed, cfg.wave_speed, cfg.jam_density, cfg.dx, cfg.dt, cfg.saturation_rate,
    ))
    capacity = speed * wave * jam / (speed + wave)
    if min(speed, wave, jam, spacing, step, rational(cfg.boundary_queue_limit)) <= 0:
        raise ValueError("Positive physical parameters are required")
    if step * max(speed, wave) > spacing or not 0 <= sat <= capacity:
        raise ValueError("Exact CFL/capacity assumptions do not hold")
    return capacity


def validate_state(box, cfg):
    validate_config(cfg)
    count = 2 * cfg.n_cells
    jam = rational(cfg.jam_density)
    if len(box.lo) != count + 2 or min(box.lo) < 0 or any(value > jam for value in box.hi[:count]):
        raise ValueError("State box is outside the physical CTM domain")


def legal_actions(signal, cfg):
    phase, age = signal
    if phase not in tuple(Phase) or not isinstance(age, int) or age < 0:
        raise ValueError("Invalid signal state")
    if phase not in (Phase.A_GREEN, Phase.B_GREEN):
        duration = cfg.yellow if phase in (Phase.A_YELLOW, Phase.B_YELLOW) else cfg.all_red
        if age >= duration:
            raise ValueError("Clearance clock outside the automaton")
        return (0,)
    if age > cfg.green_max:
        raise ValueError("Green clock outside the automaton")
    return (0,) if age < cfg.green_min else (1,) if age == cfg.green_max else (0, 1)


def signal_step(signal, action, cfg):
    phase, age = signal
    if action not in legal_actions(signal, cfg):
        raise ValueError("Illegal signal request")
    if action == 1:
        phase, age = (Phase.A_YELLOW if phase == Phase.A_GREEN else Phase.B_YELLOW), 0
    active = phase
    served = 0 if phase == Phase.A_GREEN else 1 if phase == Phase.B_GREEN else -1
    age += 1
    if phase in (Phase.A_YELLOW, Phase.B_YELLOW) and age == cfg.yellow:
        phase, age = (Phase.CLEAR_TO_B if phase == Phase.A_YELLOW else Phase.CLEAR_TO_A), 0
    elif phase in (Phase.CLEAR_TO_B, Phase.CLEAR_TO_A) and age == cfg.all_red:
        phase, age = (Phase.B_GREEN if phase == Phase.CLEAR_TO_B else Phase.A_GREEN), 0
    return (phase, age), served, active


def signal_graph(cfg):
    validate_config(cfg)
    pending = [(Phase.A_GREEN, 0)]
    graph = {}
    while pending:
        signal = pending.pop()
        if signal in graph:
            continue
        graph[signal] = [(action, *signal_step(signal, action, cfg)) for action in legal_actions(signal, cfg)]
        pending.extend(edge[1] for edge in graph[signal])
    return graph


def service_bound(graph, approach):
    visiting = set()

    @lru_cache(None)
    def longest(signal):
        if signal in visiting:
            raise ValueError("A non-service cycle exists")
        visiting.add(signal)
        options = [(1 + longest(destination)[0], (signal, action, destination))
                   for action, destination, served, _ in graph[signal] if served != approach]
        visiting.remove(signal)
        return max(options, key=lambda item: item[0]) if options else (0, None)

    start = max(graph, key=lambda signal: longest(signal)[0])
    bound = longest(start)[0]
    path = []
    current = start
    while longest(current)[1] is not None:
        source, action, destination = longest(current)[1]
        path.append({"phase": int(source[0]), "age": source[1], "action": action})
        current = destination
    return {"max_intervals_without_service": bound, "witness": path}


def exact_step(state, arrivals, served, saturation, cfg):
    count = cfg.n_cells
    spacing, step, speed, wave, jam = map(rational, (cfg.dx, cfg.dt, cfg.free_speed, cfg.wave_speed, cfg.jam_density))
    capacity = speed * wave * jam / (speed + wave)
    saturation = rational(saturation)
    result = []
    queues = []
    departures = []
    for approach in range(2):
        road = state[approach * count:(approach + 1) * count]
        queue = state[2 * count + approach]
        admission = min((queue + arrivals[approach]) / step, capacity, wave * (jam - road[0]))
        internal = [min(capacity, speed * left, wave * (jam - right)) for left, right in zip(road, road[1:])]
        exit_flow = min(capacity, speed * road[-1], saturation) if served == approach else Fraction(0)
        fluxes = [admission, *internal, exit_flow]
        result.extend(density + step / spacing * (incoming - outgoing)
                      for density, incoming, outgoing in zip(road, fluxes[:-1], fluxes[1:]))
        queues.append(queue + arrivals[approach] - step * admission)
        departures.append(step * exit_flow)
    return tuple([*result, *queues]), tuple(departures)


def observation_box(box, rates, signal, cfg):
    count = 2 * cfg.n_cells
    jam, limit, saturation = map(rational, (cfg.jam_density, cfg.boundary_queue_limit, cfg.saturation_rate))
    if saturation <= 0:
        raise ValueError("Observation normalization requires positive saturation")
    phase, age = signal
    lo = [value / jam for value in box.lo[:count]]
    hi = [value / jam for value in box.hi[:count]]
    lo.extend(min(Fraction(3), value / limit) for value in box.lo[count:])
    hi.extend(min(Fraction(3), value / limit) for value in box.hi[count:])
    lo.extend(value / saturation if cfg.observe_rates else Fraction(0) for value in rates.lo)
    hi.extend(value / saturation if cfg.observe_rates else Fraction(0) for value in rates.hi)
    fixed = [Fraction(int(mode == phase)) for mode in Phase] + [Fraction(age, cfg.green_max)]
    return StateBox(tuple(lo + fixed), tuple(hi + fixed))


class FrozenNetwork:
    """Stored float32 weights interpreted as exact rational ReLU coefficients."""

    def __init__(self, layers):
        self._action_certificates = {}
        self.layers = tuple((tuple(tuple(Fraction.from_float(float(value)) for value in row) for row in weights),
                             tuple(Fraction.from_float(float(value)) for value in biases))
                            for weights, biases in layers)
        previous = None
        for weights, biases in self.layers:
            if not weights or len(weights) != len(biases) or not weights[0]:
                raise ValueError("Invalid network layer")
            if any(len(row) != len(weights[0]) for row in weights) or (previous is not None and len(weights[0]) != previous):
                raise ValueError("Incompatible network dimensions")
            previous = len(biases)
        if not self.layers or previous != 2:
            raise ValueError("Expected a two-action ReLU network")

    def bounds(self, box, rounded=True, action_gap=False):
        low, high = box.lo, box.hi
        if len(low) != len(self.layers[0][0][0]):
            raise ValueError("Observation dimension does not match frozen network")
        for index, (weights, biases) in enumerate(self.layers):
            if action_gap and index == len(self.layers) - 1:
                weights = (tuple(right - left for left, right in zip(weights[0], weights[1])),)
                biases = (biases[1] - biases[0],)
            next_low, next_high = [], []
            for row, bias in zip(weights, biases):
                lower = bias + sum(weight * (left if weight >= 0 else right)
                                   for weight, left, right in zip(row, low, high))
                upper = bias + sum(weight * (right if weight >= 0 else left)
                                   for weight, left, right in zip(row, low, high))
                if index < len(self.layers) - 1:
                    lower, upper = max(Fraction(0), lower), max(Fraction(0), upper)
                next_low.append(outward(lower, False) if rounded else lower)
                next_high.append(outward(upper, True) if rounded else upper)
            low, high = tuple(next_low), tuple(next_high)
        return StateBox(low, high)

    def possible_actions(self, observation, legal, mask_safe=False):
        if mask_safe and len(legal) == 1:
            return legal
        if not mask_safe:
            output = self.bounds(observation)
            if any(output.lo[action] <= -10**9 for action in legal):
                raise ValueError("Finite -1e9 masking sentinel is not certified on this box")
        if len(legal) == 1:
            return legal
        certified = self._action_certificates.get(observation)
        if certified is not None:
            return (certified,)
        gap = self.bounds(observation, action_gap=True)
        gap_low, gap_high = gap.lo[0], gap.hi[0]
        return (0,) if gap_high <= 0 else (1,) if gap_low > 0 else (0, 1)


def feedback_reach(initial, rates, signal, cfg, horizon, network=None, max_boxes=512):
    """Union over possible actions, with hulls only at equal phase/clock states.

    Negative robustness is inconclusive: an interval excess is not a witness.
    Arrivals in each step lie in rates*dt independently of the observed rates.
    """
    validate_state(initial, cfg)
    legal_actions(signal, cfg)
    if len(rates.lo) != 2 or min(rates.lo) < 0 or horizon < 0 or not isinstance(horizon, int) or max_boxes < 1:
        raise ValueError("Invalid demand, horizon or abstraction budget")
    if network is not None and cfg.saturation_rate <= 0:
        raise ValueError("The frozen observation requires positive saturation")
    active = {signal: initial}
    mask_safe = False
    if network is not None:
        dimensions = 2 * cfg.n_cells
        global_low = [Fraction(0)] * (dimensions + 2)
        global_high = [Fraction(1)] * dimensions + [Fraction(3)] * 2
        global_low.extend(value / rational(cfg.saturation_rate) if cfg.observe_rates else Fraction(0) for value in rates.lo)
        global_high.extend(value / rational(cfg.saturation_rate) if cfg.observe_rates else Fraction(0) for value in rates.hi)
        global_low.extend([Fraction(0)] * 7)
        global_high.extend([Fraction(1)] * 7)
        mask_safe = min(network.bounds(StateBox(global_low, global_high)).lo) > -10**9
    queue_limit = rational(cfg.boundary_queue_limit)
    history = []
    total_pruned = 0
    arrivals_lo = tuple(value * rational(cfg.dt) for value in rates.lo)
    arrivals_hi = tuple(value * rational(cfg.dt) for value in rates.hi)
    for time in range(horizon + 1):
        lower = tuple(min(box.lo[index] for box in active.values()) for index in range(len(initial.lo)))
        upper = tuple(max(box.hi[index] for box in active.values()) for index in range(len(initial.lo)))
        history.append({"step": time, "boxes": len(active), "lo": list(map(str, lower)), "hi": list(map(str, upper))})
        if len(active) > max_boxes:
            return {"status": "inconclusive", "reason": "box_budget", "history": history, "pruned_actions": total_pruned}
        if time == horizon:
            break
        successors = {}
        for current, box in active.items():
            legal = legal_actions(current, cfg)
            try:
                actions = legal if network is None else network.possible_actions(observation_box(box, rates, current, cfg), legal, mask_safe)
            except ValueError as error:
                return {"status": "inconclusive", "reason": str(error), "history": history, "pruned_actions": total_pruned}
            total_pruned += len(legal) - len(actions)
            for action in actions:
                destination, served, _ = signal_step(current, action, cfg)
                low, _ = exact_step(box.lo, arrivals_lo, served, cfg.saturation_rate, cfg)
                high, _ = exact_step(box.hi, arrivals_hi, served, cfg.saturation_rate, cfg)
                successor = StateBox(tuple(outward(value, False) for value in low), tuple(outward(value, True) for value in high))
                successor = StateBox(tuple(max(Fraction(0), value) for value in successor.lo),
                                     tuple(min(rational(cfg.jam_density), value) if index < 2 * cfg.n_cells else value
                                           for index, value in enumerate(successor.hi)))
                successors[destination] = successor if destination not in successors else successors[destination].hull(successor)
        active = successors
    maximum = max(rational(value) for row in history for value in row["hi"][-2:])
    margin = queue_limit - maximum
    return {"status": "proved" if margin >= 0 else "inconclusive", "reason": "reachable_box_enclosure",
            "queue_margin": str(margin), "history": history, "pruned_actions": total_pruned}


def savla_fixed_embedding(first, second, minimum=min, maximum=max, choose=None):
    """Two-cell, zero-metering, known-parameter specialization of Li–Savla (14).

    beta is the CONTINUING fraction (not srm's off-ramp split). Capacity drop
    multiplier alpha=4/5, v=2/5, w=1/5, jam=15, capacity=2, beta=9/10.
    """
    speed, wave, jam, capacity, alpha, beta = map(Fraction, ("0.4", "0.2", "15", "2", "0.8", "0.9"))
    choose = choose or (lambda condition, yes, no: yes if condition else no)

    def demand(amount, congestion):
        return minimum(speed * amount, choose(congestion <= capacity / speed, capacity, alpha * capacity))

    left, right = first
    supply = maximum(Fraction(0), minimum(wave / beta * (jam - right), capacity))
    outflow = minimum(demand(left, left), supply)
    incoming = minimum(demand(left, second[0]), supply)
    return left - outflow, right + beta * incoming - demand(right, right)
