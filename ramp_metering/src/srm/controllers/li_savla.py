"""Reproduction target (deliverable D1): Li & Savla, "Output-feedback adaptive
model predictive control for ramp metering: a set-membership approach",
arXiv 2308.05265 (v3, Mar 2025).

NOT IMPLEMENTED YET. Checklist for the reproduction:

- [ ] Read Sections on the mixed-monotone embedding and compare with
      ``srm.embedding`` (our four-corner version). Note any difference in how
      the merge and diverge are modelled; adapt ``srm.ctm`` if needed.
- [ ] Implement their set-membership estimator (states + free-flow parameters,
      finite-time identification of free-flow speed and turning ratios).
- [ ] Implement their MPC: linear running/terminal costs in cell densities,
      terminal set = uncongested region, output = densities at a subset of cells.
- [ ] Reproduce their simulation claim: stable under time-varying demand with
      few mainline sensors, where a well-known benchmark becomes unstable.
- [ ] Record their assumptions we drop: constant demand, unbounded on-ramps.

Ask Prof. Savla / Zhexian Li whether code can be shared before writing this
from scratch.
"""
from __future__ import annotations

from .base import Controller


class LiSavlaAdaptiveMPC(Controller):
    name = "Li & Savla adaptive MPC"

    def __call__(self, obs):
        raise NotImplementedError("Deliverable D1: see module docstring.")
