# Midterm progress report — template

**Team:** … **Date:** … **Commit:** `git rev-parse --short HEAD`

## Status

| Deliverable | Status | Evidence |
|---|---|---|
| D0 problem description | sent / confirmed / revised | link to email or notes |
| D1 baselines + reproduction | | `results/E1_baselines/summary.md` |
| D2 PeMS stretch | | `configs/pems_<route>.yaml`, validation figure |
| D3 robust spec checker | | `results/E2_embedding/summary.md` |

## One figure per deliverable
(paste or link)

## What changed in the plan
…

## Risks
| Risk | Likelihood | Mitigation |
|---|---|---|
| Robust MPC too conservative (tubes too wide, see open item M2) | | shorter horizon, box splitting, tighter decomposition |
| Recovery spec needs binaries; MILP too slow | | coarser MPC step, `stlpy`, or drop to the storage spec plus a free-flow terminal set |
| PeMS ramp detectors missing on the chosen stretch | | choose another stretch, or estimate ramp demand by flow balance |

## Plan for D4–D5
…
