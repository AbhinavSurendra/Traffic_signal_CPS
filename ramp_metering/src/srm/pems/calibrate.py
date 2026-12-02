"""Fit a triangular fundamental diagram per station from 5-minute PeMS data.

Steps (deliverable D2):
1. density per lane k = q / v  (veh/mi/lane), from flow per lane and speed;
   for stations without speed, use occupancy with an effective vehicle length
   (``density_from_occupancy``).
2. free-flow speed vf = median speed over low-density samples;
3. capacity per lane = high quantile of flow per lane;
4. congested branch: least-squares fit q = w (k_jam - k) on samples with k > k_c.
   If there are too few congested samples, fall back to a default jam density.

Then :func:`to_cells` turns per-station fits into the ``cells:`` block of a
config, with one cell per station (cell length = station length).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TriangularFD:
    vf_mph: float
    capacity_vphpl: float
    w_mph: float
    jam_vpmpl: float
    n_congested: int

    @property
    def k_crit(self) -> float:
        return self.capacity_vphpl / self.vf_mph


def density_from_occupancy(occupancy: np.ndarray, eff_length_ft: float = 22.0) -> np.ndarray:
    """veh/mi/lane from occupancy fraction; 22 ft ~ vehicle plus loop length (calibrate!)."""
    return np.asarray(occupancy) * 5280.0 / eff_length_ft


def fit_triangular_fd(flow_vph_per_lane: np.ndarray, speed_mph: np.ndarray,
                      k_low: float = 15.0, cap_quantile: float = 0.98, min_congested: int = 20,
                      default_jam_vpmpl: float = 150.0) -> TriangularFD:
    q = np.asarray(flow_vph_per_lane, float)
    v = np.asarray(speed_mph, float)
    ok = np.isfinite(q) & np.isfinite(v) & (v > 1.0) & (q >= 0)
    q, v = q[ok], v[ok]
    k = q / v
    free = k < k_low
    vf = float(np.median(v[free])) if free.sum() >= 10 else float(np.quantile(v, 0.85))
    cap = float(np.quantile(q, cap_quantile))
    k_c = cap / vf
    cong = k > 1.1 * k_c
    if cong.sum() >= min_congested:
        # q = w*k_jam - w*k  ->  linear fit q ~ a + b k with b = -w
        b, a = np.polyfit(k[cong], q[cong], 1)
        w = max(-b, 1e-3)
        k_jam = a / w
        if not (k_jam > k_c and np.isfinite(k_jam)):
            w, k_jam = cap / (default_jam_vpmpl - k_c), default_jam_vpmpl
    else:
        k_jam = default_jam_vpmpl
        w = cap / (k_jam - k_c)
    return TriangularFD(vf, cap, float(w), float(k_jam), int(cong.sum()))


def to_cells(fits: list[TriangularFD], lengths_mi: list[float], lanes: list[int]) -> list[dict]:
    """Config ``cells`` entries from per-station fits (add on/off-ramps by hand)."""
    return [{"length_mi": float(L), "lanes": int(n), "vf_mph": round(f.vf_mph, 1),
             "capacity_vphpl": round(f.capacity_vphpl, 0), "jam_vpmpl": round(f.jam_vpmpl, 1)}
            for f, L, n in zip(fits, lengths_mi, lanes, strict=True)]
