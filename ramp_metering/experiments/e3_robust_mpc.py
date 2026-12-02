"""E3 (deliverable D4): robust STL-MPC vs baselines under parameter and demand uncertainty.

STUB. Planned protocol:
* 50 runs; true parameters drawn once per run from ParamBox.around(nominal, rel=0.05);
  demand scaled by a factor drawn from [0.95, 1.05]; sensors at a sparse layout from E2.
* Controllers: ALINEA+override, ALINEA+queue-mgmt, NominalLPMPC (nominal params), RobustSTLMPC.
* Report per controller: storage violations (count of runs with rho_storage < 0), recovery
  violations, TTS mean and spread, solve time per step.
* Output: results/E3_robust_mpc/{summary.csv, summary.md, violations.png}.
"""
raise SystemExit("E3 is a stub until RobustSTLMPC is implemented (DELIVERABLES.md, D4).")
