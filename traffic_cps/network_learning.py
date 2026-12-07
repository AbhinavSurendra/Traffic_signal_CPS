"""Causal physics-based observations and matched cost objectives for the corridor.

Keep the original rate-free 31 local features. Append the same 11 channels
per outgoing movement, with ablations implemented by masking channels rather
than changing network capacity. No future downstream action is observed.
"""
import numpy as np
from .network import A2
from .core import receiving_flux

MODES = ("local", "timing", "supply", "both")
FEATURES = ("internal", "receiving_fraction", "storage_fraction",
            "travel_over_clearance", "down_A_green", "down_A_yellow",
            "down_clear_to_B", "down_B_green", "down_B_yellow",
            "down_clear_to_A", "down_elapsed_over_green_max")


def observation(corridor, junction=0, mode="both"):
    """Same-size float32 vector for all information ablations.

    Mapping is specific to the existing one-way corridor. J1's A movement
    feeds J2's A approach. All other movements terminate at sinks. Internal
    indicator is retained in all modes (constant for the trained J1). Timing
    is the current downstream phase/clock and physical travel time, not a
    prediction of a future adaptive decision. Supply is current inlet
    receiving capacity and total occupied storage, not a full density field.
    """
    if mode not in MODES or junction not in (0, 1):
        raise ValueError("unknown observation mode or junction")
    cfg = corridor.cfg
    local = corridor.view(junction, observe_rates=False).observation()
    extra = np.zeros((2, len(FEATURES)), dtype=np.float32)
    if junction == 0:
        extra[0, 0] = 1.
        if mode in ("supply", "both"):
            extra[0, 1] = receiving_flux(cfg, corridor.density[A2, 0])/cfg.capacity
            extra[0, 2] = corridor.density[A2].mean()/cfg.jam_density
        if mode in ("timing", "both"):
            signal = corridor.signals[1]
            travel = cfg.n_cells*cfg.dx/cfg.free_speed
            extra[0, 3] = travel/((cfg.yellow+cfg.all_red)*cfg.dt)
            extra[0, 4+int(signal.phase)] = 1.
            extra[0, 10] = signal.elapsed/cfg.green_max
    return np.concatenate((local, extra.ravel())).astype(np.float32)


def step_cost(info, junction=0, objective="global", dt=1.):
    """Pre-step vehicle-time, with shared A2 counted once globally."""
    if objective == "global":
        return float(info["mass"])*dt
    if objective != "local" or junction not in (0, 1):
        raise ValueError("unknown objective or junction")
    start = 2*junction
    q = info["source"][:2] if junction == 0 else info["source"][2:]
    return float(info["road_mass"][start:start+2].sum()+q.sum())*dt
