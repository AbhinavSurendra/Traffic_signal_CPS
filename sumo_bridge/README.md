# SUMO visualization and cross-check

Task-board item: **Visualization Tool** ("make our project work with a visualization tool like SUMO").
Owner: Dhruvi Jodhawat. Branch: `dhruvi/sumo-visualization`, cut from `interactive-dashboard` at `bcc5eaf`.

This adds files only. No existing file in the repository is changed, and nothing is retrained.

## What it does

`sumo_bridge/` runs the group's **unchanged** controllers (fixed time, max-pressure, committed Double DQN
`outputs/final/dqn.pt`) on [SUMO](https://sumo.dlr.de), a microscopic simulator with individual cars, instead of
the group's cell transmission model (CTM).

Every second:

1. SUMO vehicle positions are binned into the ten 15 m cells per road. This gives the density vector the CTM
   exposes. Cars SUMO could not insert yet form the entry queue.
2. That state is written into a `CTMIntersection` object, so `policy.act(...)` sees exactly its usual
   observation.
3. The request passes through the group's own `SignalController`: 8–40 s greens, 3 s yellow, 2 s all-red, the
   same legality rules. The phase it serves is set on the SUMO traffic light.
4. Arrivals are the Poisson draws the CTM makes for the same seed, so both simulators see identical arrival
   counts.

The network mirrors the CTM: two one-lane 150 m approaches at 15 m/s, and cars with a 6.67 m jam spacing
(1/ρ_J). The driver reaction time `tau = 1.3 s` was calibrated so a released queue discharges at
0.567 veh/s (CTM: 0.56). The road stores 22 cars at jam (CTM: 22.5).

## Results (24 held-out test episodes: seeds 2101–2112, variable and wave demand)

| | CTM (group model) | SUMO |
|---|---|---|
| Fixed time (24 s), mean veh·s | 5,496 | 5,160 |
| Max-pressure (margin 8) | 4,939 | 4,900 |
| Double DQN | 4,786 | 4,591 |
| DQN vs fixed time | −12.9% [−1003, −423] veh·s | **−11.0%** [−802, −338] |
| DQN vs max-pressure | −3.1% [−328, +27] (unresolved) | **−6.3%** [−468, −140] |

Brackets are 95% paired bootstrap intervals over episodes. The CTM column reproduces the committed
`outputs/final/episode_metrics.csv` to 2×10⁻¹² veh·s. CTM and SUMO episode costs correlate at 0.992.

**Reading:** the DQN's ranking survives a change of simulator it was never trained on. Its advantage over fixed
time is similar, and its advantage over max-pressure becomes resolved in SUMO. This is a robustness check of
*performance*. It does not change the group's mechanism finding: the DQN still does not use arrival timing the way
the threshold rule does.

**Differences to keep in mind:** SUMO cars accelerate and brake. Yellow lets a car through if it cannot stop,
where the CTM discharges nothing on yellow. Start-up loss makes the first cars of a queue slower. Binning whole
cars into 15 m cells gives a coarser density than the CTM. These are part of the point of a cross-check, but they
also mean SUMO costs are not the same model quantity as CTM costs.

## Run it

```bash
pip install -r requirements-sumo.txt          # eclipse-sumo and traci wheels; no separate SUMO install needed
python scripts/sumo_crosscheck.py             # ~2 min; writes outputs/sumo_crosscheck/episodes.csv, summary.json
python scripts/sumo_figures.py                # fig_sumo_comparison.png, fig_sumo_trajectories.png
python -m pytest -q tests/test_sumo_bridge.py # skipped if SUMO is not installed
```

Watching an episode live in the SUMO GUI:

```bash
python scripts/sumo_crosscheck.py --gui --seed 2101 --policy dqn   # or --policy fixed / pressure
```

On macOS `sumo-gui` needs [XQuartz](https://www.xquartz.org) (an X11 server). Linux and Windows work as is. The
headless runs and figures need no GUI.

## Files

- `sumo_bridge/network.py`: writes the SUMO network, routes and config, using `netconvert` from the wheel.
- `sumo_bridge/plant.py`: `SumoIntersection.run(policy, ...)`, the closed loop described above.
- `scripts/sumo_crosscheck.py`: the 72-run comparison (3 policies × 24 episodes, each in CTM and SUMO).
- `scripts/sumo_figures.py`: the two figures.
- `tests/test_sumo_bridge.py`: no conflicting signal strings, identical arrivals to the CTM, legal phase order,
  and density never above jam.
- `outputs/sumo_crosscheck/`: results and figures.
