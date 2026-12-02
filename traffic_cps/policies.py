"""Control policies. All policies receive environment observations and legal action masks."""
from __future__ import annotations
import numpy as np
from .core import CTMIntersection, Phase


class FixedTime:
    def __init__(self, green_seconds=22):
        self.green_seconds = green_seconds
    def act(self, env: CTMIntersection):
        legal = env.signal.legal_actions()
        return int(legal[1] and env.signal.elapsed >= self.green_seconds)


class MaxPressure:
    """Queue-pressure-inspired baseline, subject to signal feasibility constraints.

    For this two-sink intersection, downstream pressure is zero. Uses upstream
    congested mass + virtual source queues, not just vehicles at the stop line.
    Clearances must be considered; this is an engineering adaptation, not the
    infinite-horizon max-pressure stability theorem.
    """
    def __init__(self, switch_margin=2.0):
        self.switch_margin = switch_margin
    def act(self, env: CTMIntersection):
        legal = env.signal.legal_actions()
        if not legal[1]:
            return 0
        if not legal[0]:
            return 1
        q = env.congested_vehicle_count
        current = env.signal.green_approach
        other = 1-current
        return int(q[other] > q[current] + self.switch_margin)


class GreedyService:
    """Greedy queue-based control; a weaker reference without explicit margin."""
    def act(self, env):
        legal = env.signal.legal_actions()
        if not legal[1]: return 0
        if not legal[0]: return 1
        q = env.congested_vehicle_count
        return int(q[1-env.signal.green_approach] > q[env.signal.green_approach])
