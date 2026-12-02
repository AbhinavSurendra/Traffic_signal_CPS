"""E4 (deliverable D5): spec-feasible demand region on the toy line.

STUB. Planned protocol:
* Grid over peak demand of ramp A and ramp B (e.g. 300..900 veh/h each), mainline peak fixed.
* For each grid point: does SOME metering policy meet phi for every parameter in the box?
  Start with the nominal model (box of zero width): a full-horizon optimisation that minimises
  the total spec violation. Caveat (docs/model.md, M5): the relaxed CTM can hold back mainline
  flow, which over-estimates the region; constrain mainline flows to their CTM values or verify
  each candidate policy in the plant.
* Overlay the bounded-queue (throughput) region from Li & Savla for comparison.
* Output: results/E4_feasible_region/{grid.csv, region.png}.
"""
raise SystemExit("E4 is a stub (DELIVERABLES.md, D5).")
