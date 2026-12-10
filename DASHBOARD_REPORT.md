# Interactive dashboard and real-traffic replay — report

Branch `interactive-dashboard` (cut from `main`). This report covers the **interactive dashboard** and the
**real-data replay** built on top of the existing study. It does not replace `REPORT.md`, `INVESTIGATION.md`, or the class
manuscript, which are unchanged historical records. The simulator core (`traffic_cps/`) is unchanged.

## 1. Summary

* We built a Streamlit dashboard that (a) browses the committed results of the study, (b) **animates the signal running
  live** with the trained policy choosing keep/switch every second, and (c) **replays real, public traffic data** through
  the simulator under both the real controller's logged signal plan and our policies, side by side.
* Real data: one fully actuated four-leg intersection in Zurich (public, 1-second signal states and loop detectors,
  Jan–Feb 2019).
* Across **129 real 30-minute windows (43 weekdays)** at the logged demand, every adaptive policy except max-pressure had
  lower average time in system than the replayed real plan, and the committed Double-DQN did so on **43 of 43 days**
  (−8.6 s per vehicle, 95% CI −8.9 to −8.3).
* **This is not a clean "our policy beats real life."** The logged plan serves no vehicle approach about half of the time
  (46% green availability vs 79–89% for our policies), because that time belongs to pedestrians, trams, bikes and
  conflicts that our two-approach model does not represent. Against **fixed-time**, the closest like-for-like control, the
  DQN is still better (−3.9 s, CI −4.3 to −3.5) but that is a model-only result on light traffic far from the DQN's
  training demand. See Section 7 before quoting any number.

## 2. What was built

| Dashboard page | What it shows |
|---|---|
| Live decisions | One intersection. The chosen policy decides every second from the current state; change policy, arrival rates, or override the signal while it runs. Q-values, legal-action mask, rolling chart, decision log. |
| Real traffic replay | Real logged arrivals through two simulated intersections side by side: the real controller's logged greens vs a policy deciding live. Cumulative cost difference over time and a 129-window benchmark. |
| Live signal simulation | Pre-computed 300 s episode(s), animated; compare two policies on identical random arrivals. |
| Overview, Policy comparison, Bellman switching map, Platoon rule, Theory vs CTM vs DQN, Inlet counterfactuals, Connected intersections, Learning factorial, Regime map | Interactive views of the CSV/JSON results already committed in `outputs/` (no simulation is rerun). |

Implementation notes:

* `dashboard/app.py` — Streamlit app. `dashboard/sim_view.py` — runs the real `CTMIntersection` and draws it.
* The two **live** pages draw on a browser `<canvas>` and request each next simulated second from a small local HTTP
  endpoint (`dashboard/live_component.py`) started inside the Streamlit process. The policy still decides in Python every
  tick, but Streamlit is never re-rendered per tick, which removed the flicker from the first version.
* `dashboard/real_data.py` — dataset download (hash-checked), reduction, and window extraction.
  `dashboard/replay.py` — injects real arrivals and the real signal plan without editing the simulator core.
* `scripts/real_data_benchmark.py` — the multi-window comparison. `tests/test_dashboard_replay.py` — synthetic tests.

## 3. Running instructions

Tested with Python 3.13, Streamlit 1.68, Plotly 7.2, PyTorch 2.11 on macOS. Run everything from the repository root of the
`interactive-dashboard` branch (`git checkout interactive-dashboard`; it is a local branch, not pushed).

```bash
# 1. Install (a virtual environment is recommended)
python -m pip install -r requirements.txt            # simulator, PyTorch, pytest
python -m pip install -r requirements-dashboard.txt  # Streamlit, Plotly (PyTorch is needed for the DQN policy)

# 2. Launch the dashboard
streamlit run dashboard/app.py                       # or: make dashboard
# open http://localhost:8501  (the app opens on "Live decisions")
```

Using the pages:

* **Live decisions:** press **▶ Start**. Choose the policy and the arrival rates (sliders) while it runs; "Override" can force
  a switch or keep when the signal automaton allows it (green stays within 8–40 s; yellow and all-red cannot be overridden).
  The run stops at 1200 s.
* **Real traffic replay:** the first visit shows a **Download and prepare the Zurich dataset** button (19 MB, SHA-256 checked,
  stored in git-ignored `data/external/`; needs internet once). Then pick a day, start time, and duration and press **▶ Start**.
  Windows during the controller's non-operating hours (about 01:00–05:30) or with missing data show a message instead.
  Keep demand ×1 for real traffic; ×1.5 and ×2 are hypothetical stress tests.
* The live pages talk to a local endpoint, so open the dashboard on the machine that runs it.

Re-creating the benchmark and tests:

```bash
python scripts/real_data_benchmark.py     # a few minutes; writes outputs/real_data/benchmark.csv and summary.json
python -m pytest -q                       # 57 tests (53 existing + 4 new synthetic replay tests)
```

Stop the server with Ctrl-C (or `pkill -f "streamlit run"` if it runs in the background). Troubleshooting: if a live page shows
an error line next to the buttons, the local endpoint is unreachable (for example the dashboard is opened from another machine).

## 4. Where the data comes from

**Genser, A., Makridis, M. A., Yang, K., Ambühl, L., Menendez, M., Kouvelas, A.** "A traffic signal and loop detector dataset of
an urban intersection regulated by a fully actuated signal control system." *Data in Brief* 48 (2023) 109117,
doi:10.1016/j.dib.2023.109117. Data: ETH Research Collection, doi:10.3929/ethz-b-000556642, file
`Traffic_Signal_Control_Dataset.zip` (19,445,900 bytes, SHA-256 `eeb5a142cd40f4a11631f47e2ff0a53aba996414667c61cdd558e37941955221`).
License: *In Copyright – Non-Commercial Use Permitted*. The raw data is **not** committed to this repository; only our derived
benchmark summaries are.

Contents: four CSV files (2019-01-01 to 2019-02-28, local time), one row per second, 12 signal groups (`sg1`–`sg12`) and 10 loop
detectors (`d1`–`d10`). The intersection has 30 km/h north–south and 50 km/h east–west approaches, trams on the north–south axis,
and is actuated with public-transport priority.

How we reduce it to our two-approach model (`dashboard/real_data.py`):

* **Real signal plan.** East–West group = `sg1`, `sg4`, `sg5`; North–South group = `sg2`, `sg6`. Once the status code below is
  excluded they are never green together, so they form two conflicting phases. Pedestrian (`sg7`–`sg10`), bike (`sg3`) and tram
  (`sg11`, `sg12`) signals are not modeled. The logged plan was observed at roughly a 48 s cycle with about 15 s E–W and 8 s N–S greens (one weekday morning; it is actuated, so it varies).
* **Status code 8.** About 16% of rows carry the value 8 in every vehicle signal simultaneously (roughly 01:00–05:30, a non-operating
  mode). We treat state 1 only as green and refuse any window containing code 8.
* **Arrivals.** Rising edges of upstream loop detectors, one vehicle each: East approach D5 (43 m) for the E–W group; North D4 (18 m)
  plus South D7 (15 m) for the N–S group. Each is shifted earlier by the free-flow travel time from the entrance of our 150 m link to
  the detector (7 s for D5, 9 s for D4 and D7) so a vehicle reaches the detector at its logged time.
* **Logged demand is light.** Weekday means: E–W about 230 / 190 / 280 veh/h and N–S about 55 / 90 / 100 veh/h at 07:00, 12:00 and
  17:00. The policies were trained on roughly 650–1050 veh/h per approach. The mean window holds 154.5 vehicles.

## 5. Method

For each window the same arrival counts (and a 60 s history for rate estimation) are fed to two simulated intersections that use the
repository's unmodified CTM and timed-automaton code: (a) the **real plan**, where the served approach each second is taken from the
log; (b) a **policy** acting under our signal rules (green 8–40 s, yellow 3 s, all-red 2 s). Policies see only the physical state and
a *causal* trailing-60-second arrival-rate estimate, never future arrivals. Policies compared: the committed Double-DQN checkpoint
(`outputs/final/dqn.pt`, SHA-256 prefix `ae3349f29a655236`, **not retrained**), max-pressure (margin 8) and fixed-time (24 s green)
with the settings the original run selected on validation seeds, and a greedy queue-service baseline.

* **Windows (fixed in advance):** every usable weekday at 07:00, 12:00 and 17:00, 1800 s each: 129 windows over 43 days.
* **Metric:** mean time in system per arriving vehicle = cumulative vehicle-seconds / arrivals. It includes free-flow travel time and the
  source queue, identically for all runs. It is a model quantity, not measured delay.
* **Statistics:** per-day means, then a bootstrap over days (5000 resamples) for the policy-minus-reference difference; windows within a
  day are correlated, so days are resampled.
* **Checks:** the simulator reproduces the committed per-episode numbers (seed 2101, fixed-time: 4090 vehicle-seconds, identical to
  `outputs/final/episode_metrics.csv`); injected arrivals equal the logged totals; vehicle mass conservation holds in both runs
  (the simulator raises otherwise); and policies receive only past arrivals (all covered by `tests/test_dashboard_replay.py`).

## 6. Results

Mean time in system per vehicle (s), average over 43 days. "Any green" is the share of seconds during which at least one approach is
served.

| Policy | ×1 logged demand | any green | ×2 (hypothetical) | any green |
|---|---|---|---|---|
| Real logged plan (replayed) | 26.7 | 46% | 60.1 | 46% |
| Max-pressure (m=8) | 26.4 | 89% | 28.8 | 89% |
| Fixed-time (24 s) | 22.0 | 83% | 27.3 | 83% |
| **Double-DQN** (committed) | **18.1** | 85% | **20.9** | 84% |
| Greedy queue service | 15.2 | 79% | 18.9 | 78% |

Paired differences at ×1 (negative favors the policy; CI from the day bootstrap; days = days the policy was better of 43):

| Policy | vs real plan | days | vs fixed-time (like-for-like) | days |
|---|---|---|---|---|
| Double-DQN | −8.57 s [−8.89, −8.25] | 43 | −3.91 s [−4.29, −3.51] | 42 |
| Greedy | −11.44 s [−11.71, −11.17] | 43 | −6.79 s [−7.07, −6.52] | 43 |
| Fixed-time | −4.65 s [−5.04, −4.25] | 43 | — | — |
| Max-pressure | −0.23 s [−0.55, +0.07] | 26 | +4.42 s [+4.01, +4.82] | 0 |

At ×2 every policy is far better than the unchanged logged schedule (for example DQN −39.1 s), but that scenario replays a fixed schedule
under traffic it was never meant to carry (end-of-window vehicles in system 19.5 for the real plan vs 4.0 for the DQN), so it is a stress
test of the model, not a statement about the real controller. Policy switch counts per 30 min at ×1: DQN 55, fixed-time 62, greedy 76,
max-pressure 40 (policy switch requests; the real plan's 71 counts green onsets, a slightly different definition).

## 7. Where our experiment wins — and how far to trust it

**What holds up**

* On the model's terms, the committed DQN is consistent: it beats the replayed logged plan on every one of the 43 days, and it beats
  fixed-time on 42 of 43 days with the same simulator, arrivals and signal rules, even though it was trained on much heavier traffic and
  never saw this data.
* Max-pressure (m=8) ties the logged plan at ×1 and is worse than fixed-time, so the advantage is not automatic for every adaptive rule.
* The live pages let you watch when each policy switches against the logged plan, with the cumulative cost difference updating as the
  window runs. We have not analyzed *where* in the cycle the difference accumulates, so we make no mechanism claim beyond the green-share
  and fixed-time comparisons above.

**What it does not show**

* The headline −8.6 s is mostly **availability, not cleverness**: the logged plan gives cars green about 46% of the time, the policies
  80–90%. Fixed-time shows what availability alone buys (−4.7 s); the DQN's extra −3.9 s over fixed-time is the part attributable to
  timing, and it is model-only.
* The greedy rule is best here, which says more about the metric than about greedy control: in this model extra switching costs only 5 s
  of clearance, and pedestrians, trams, safety and comfort are not charged.

## 8. Limitations

1. **Two-phase abstraction.** Pedestrians, bikes, trams (and their signal priority), left turns, multiple lanes and turning movements are
   not modeled. The logged plan's non-vehicle time is free capacity to our policies. This is the main bias in our favor.
2. **Demand is partial and light.** The West approach has no detector, one detector counts a single lane per approach, rising-edge counts
   merge when a queue covers the detector, and trams and bikes are included in some detections. True demand is higher.
3. **Out-of-distribution test.** The DQN was trained on about 650–1050 veh/h per approach; this intersection carries up to about 290 veh/h.
   Good behavior here is not evidence about congestion at heavier loads, and it is untested near the model's saturation limit.
4. **Model, not measurement.** There is no measured real delay or queue to compare against. "Real" means the real controller's *logged
   timing* replayed in our model with real arrivals. The injected arrivals do not depend on the signal, and spillback is not modeled.
5. **Single intersection, one season.** One site, two winter months (2019, before COVID-era patterns), 129 windows at three hours of day.
   Windows within a day are correlated, which the bootstrap accounts for, but it is not a random sample of traffic conditions.
6. **Initial conditions.** Runs start empty; the policy starts with the E–W approach green while the real plan starts at its logged phase.
   Differences from this are small at these loads but are not zero.
7. **Demand scaling** (×1.5, ×2) uses deterministic error diffusion of logged counts. It preserves the time pattern but is hypothetical and
   the logged plan is not adaptive to it.
8. **Statistical scope.** Confidence intervals resample days only; they do not cover model misspecification, detector error, or policy
   (training-seed) variance. The committed checkpoint is one training run. The earlier synthetic study found the DQN's advantage over
   max-pressure uncertain at the original snapshot; nothing here removes that caveat.
9. **No safety or legality claims.** Yellow is modeled as zero discharge and the 8–40 s / 3 s / 2 s rules are a modeling choice, not
   engineering compliance. This is a research prototype, not a certified controller.

## 9. Possible next steps (not done)

* Add pedestrian and tram phases, or compare only against logged *vehicle-green* time, so the opponent is like-for-like.
* Add a switching/pedestrian-service penalty and report it, rather than raw vehicle-seconds only.
* Find a busier real intersection (for example high-volume arterial ATSPM data) and test near saturation; retrain or fine-tune on real
  demand and keep a held-out period.
* Estimate true demand better (stop-line and queue-length data, a West detector) before drawing congestion conclusions.

## 10. Files and provenance

| Path | Purpose |
|---|---|
| `dashboard/app.py`, `sim_view.py`, `live_component.py` | App, simulation drawing, browser live pages and local step endpoint |
| `dashboard/real_data.py`, `dashboard/replay.py` | Dataset handling; real-arrival and real-plan replay |
| `scripts/real_data_benchmark.py` | 129-window comparison |
| `outputs/real_data/benchmark.csv`, `summary.json` | Per-run results and bootstrap summary (derived; no raw third-party data) |
| `tests/test_dashboard_replay.py` | Synthetic tests for the replay machinery |
| `data/external/zurich/` (git-ignored) | Downloaded raw zip and compact derived arrays |
| `requirements-dashboard.txt`, `Makefile` (`make dashboard`) | Dashboard dependencies and launcher |

Everything above was produced on this branch; `git log interactive-dashboard` lists the commits, and `main` is untouched.
