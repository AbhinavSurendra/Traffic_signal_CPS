# Physics-Based and Formally Constrained Reinforcement Learning for Adaptive Traffic-Signal Control

**CSCI 513: Autonomous Cyber-Physical Systems — Implementation and Preliminary Project Report**  
**Date:** December 2026  
**Status:** Executable prototype; preliminary numerical evidence, not a publication-ready physical theory.

> **Follow-up (2 Dec 2026).** This report's text and `outputs/final/` are unchanged.
> [`INVESTIGATION.md`](INVESTIGATION.md) verifies the snapshot and qualifies three statements:
>
> * **§7.3:** the reduced Bellman solver rounded away red-phase arrivals. With exact queues its map
>   is the exhaustive rule at every horizon tested, so the boundary does not "move with horizon".
> * **§7.1:** the 3.1% DQN result is one draw from a recipe whose training seeds range from −11% to
>   +7% against max-pressure.
> * **§7.4:** an exact full-CTM planner shows when, and by how much, vehicle positions change the
>   optimal switch.
>
> **Second round (same day).** [`INVESTIGATION.md`](INVESTIGATION.md) §6–8 add three results:
>
> * Positions matter through stop-line arrival times: a delay-balance rule on arrival curves
>   reproduces the exact planner.
> * A regime map shows when positions are worth something: 2–5 s of delay per vehicle, growing
>   with lost time, platooned arrivals and road length.
> * The DQN's network uses positions when trained to imitate the planner, so its count-like
>   behaviour comes from its training. Compare road lengths on signal delay, not total
>   vehicle-time.

## Abstract

We develop a hybrid cyber-physical framework for an isolated two-phase signalized intersection. Traffic on each inbound approach satisfies a Lighthill–Whitham–Richards (LWR) scalar conservation law, implemented with a mass-conservative Godunov/Cell Transmission Model (CTM). Signal timing is represented by a finite-state timed automaton with a minimum and maximum green, a yellow period, and an all-red clearance interval; the learned controller cannot bypass these constraints. A masked double-DQN policy learns when to request switching under uncertain incoming demand. We compare its closed-loop performance with fixed-time and queue-pressure controls using matched test seeds, and independently monitor physical conservation, queue-capacity robustness, and bounded service. An additional, explicitly reduced two-queue Bellman solver generates a first-principles switching map for interpretation. In 24 held-out demand/seed cases of 300 seconds each, the DQN used an average of **4,786 vehicle-seconds**, against **5,496** for a validation-tuned fixed-time signal and **4,939** for a validation-tuned max-pressure-inspired controller. This corresponds to **12.9%** and **3.1%** lower cumulative vehicle-time, respectively. The latter improvement is uncertain (paired bootstrap interval includes no difference). In a matched-mass spatial diagnostic, the trained network did **not** show distinct choices on the tested coarse state grid; spatial-memory dependence is an open research question, not an established result.

## 1. Research question and course context

Our motivating question is **when and why a traffic signal should switch**, and whether learned switching decisions can be understood using an independently computed Bellman action comparison rather than a fitted interpretability surrogate. The project is aligned with CSCI 513 exercises in synchronous/timed/hybrid systems (HW1), LTL/STL and control Lyapunov functions (HW2), and Markov chains, control barrier functions, MDPs, and reward design (HW3). The CARLA mini-project introduced independent evaluation of actual simulator traces against STL specifications; our monitor follows this architectural principle.

The course-specific final-project page-count and grading rubric were not fully available in the provided materials. The present document is a complete draft that can be adapted to the instructor's exact report template.

## 2. Physical model

For each approach a ∈ {A,B}, road density ρ_a(x,t) satisfies

$$
\partial_t\rho_a+\partial_x Q(\rho_a)=0,\qquad Q(\rho)=\min(v_f\rho,\,w(\rho_{jam}-\rho)).
$$

The CTM uses Δx=15 m, Δt=1 s, v_f=15 m/s, w=5 m/s, and ρ_jam=0.15 veh/m. The CFL condition Δt max(v_f,w)/Δx ≤ 1 is exactly satisfied. The fundamental-diagram capacity is 0.5625 veh/s. Each of the two roads contains ten cells, representing 150 m of inbound space.

The interface flow is

$$
F_{i+1/2}^n=\min\{D(\rho_i^n),S(\rho_{i+1}^n)\},\quad D(\rho)=\min(v_f\rho,Q_{max}),\quad S(\rho)=\min(Q_{max},w(\rho_{jam}-\rho)),
$$

and the update is

$$
\rho_i^{n+1}=\rho_i^n+\frac{\Delta t}{\Delta x}(F_{i-1/2}^n-F_{i+1/2}^n).
$$

At the stop line, the departure flux is the smaller of sending demand and the saturation rate 0.56 veh/s when green, and zero during the opposing green, yellow and all-red periods. Exogenous arrivals enter an upstream **virtual source queue**, from which vehicles may enter the first CTM cell subject to receiving supply. This prevents silent vehicle disappearance when upstream capacity is reached. Source queues are counted in all occupancy costs and monitored as overflow proxies.

**Physical scope:** Each approach is one lane with a sink downstream, no turning ratios, pedestrian movements, coordinated neighboring junctions, or within-intersection lane geometry. We model yellow as zero permitted throughput as a conservative research abstraction; this is not an engineering-law-compliant treatment of dilemma zones or conflict clearance.

## 3. Hybrid signal automaton

Modes are A_GREEN, A_YELLOW, CLEAR_TO_B, B_GREEN, B_YELLOW, CLEAR_TO_A. The allowed RL requests during a green are keep and switch, except keep is mandatory before 8 seconds and switch is mandatory by 40 seconds. A switch immediately enters a 3-second yellow and then a 2-second all-red, followed by the opposing green. During clearance, actions are forced and nonconflicting. The signal implementation raises an exception on illegal requests; the RL agent also uses the legal-action mask when selecting and learning actions.

This decomposition separates (i) the physical density state, (ii) the discrete signal state, (iii) the timing clock and guards, and (iv) a high-level learned decision. It is an explicit course connection to timed/hybrid automata.

## 4. Learning control formulation

The observable state is the flattened density field in both roads, both source queue lengths, the **current** arrival rates (not future realizations), one-hot signal mode, and elapsed phase time. This is 31 input features for ten CTM cells per road. The action space is {keep, request switch}, constrained by the signal automaton. Poisson arrivals are used for stochastic runs, with either alternating 60-second demand blocks or sinusoidal exogenous variation.

The stage reward is proportional to negative vehicle-time currently spent inside the modeled system:

$$
r_n=-\frac{\Delta t}{50}\left(\sum_{a,i}\rho_{a,i}^n\Delta x+\sum_a q_{a,source}^n\right).
$$

Thus, a controller does not benefit from moving cars into an uncounted queue outside the modeled link. Delayed switch penalties arise from the lost outflow during clearance, not from an arbitrary penalty per switch. The prototype uses a **masked double-DQN** with two 64-unit hidden layers, replay memory, a target network, 180 training episodes of 300 steps, and a decreasing exploratory action rate. These are engineering choices, not claimed optimal hyperparameters. The policy was trained on independently seeded realizations; its actions do not access true future arrivals.

## 5. Baselines and independent test design

We compare against fixed-time phase switching and a queue-pressure-inspired controller, both subject to exactly the same automaton. Unlike a formal network max-pressure theorem, the implementation uses upstream congested mass plus source queues with zero downstream pressure; it is an engineering two-sink adaptation. The fixed-time duration is selected from {12,16,20,24,30,36} seconds and the pressure-switch margin from {0,1,2,3,5,8,12} vehicles on **validation** seeds 1101–1106 and both demand profiles. The selected parameters are **24 seconds** and a margin of **8 vehicles**.

Final performance is evaluated only on 24 held-out cases: seeds 2101–2112 crossed with the two demand profiles. Each policy encounters the identical exogenous arrival streams under a given case. The network was not trained on either the validation or held-out seeds. Each test episode is 300 seconds long. The principal objective is *total vehicle-seconds*, not the mean reward of training episodes. Throughput, final vehicles remaining, and switch count are additional diagnostics.

## 6. Course-oriented formal monitoring

The trace monitor is independent of the learning policy and consumes actual CTM states. It checks:

1. **Legal nonconflicting greens:** G ¬(green_A ∧ green_B), structurally enforced by the one-mode automaton. Phase guards and legal requested actions are separately checked.
2. **Queue-capacity proxy:** G_[0,T](Q_source,a ≤ 45 vehicles) for each approach. Its quantitative robustness is min_(t,a)(45 − Q_source,a(t)); negative values flag violations. Because these are virtual boundary queues, the threshold is an operational warning, not proof of physical storage safety.
3. **Bounded green service:** G_[0,T−50](congested_a > 2 → F_[0,50](green_a)), evaluated for time steps where the antecedent holds. The property guarantees a **green opportunity**, not complete discharge or a vehicle-level maximum waiting time.
4. **Numerical conservation:** maximum per-step absolute mass residual and nonnegativity/jam-density checks.

The legal-signal checks hold by construction; queue and service properties are monitored empirically. **No controller can guarantee bounded queues for arbitrary incoming demand**. These finite-trace results are not a formal global proof and do not replace quantitative model checking for uncertain arrivals.

## 7. Numerical results

### 7.1 Held-out performance

| Policy | Mean total vehicle-seconds ± SD | Mean occupancy (vehicles) | Mean discharged (vehicles) | Mean final vehicles | Mean phase switches |
|---|---:|---:|---:|---:|---:|
| Double-DQN | **4,786.2 ± 2,044.9** | **15.95** | 116.78 | 22.85 | 7.71 |
| Max-pressure (validation-tuned) | 4,939.4 ± 2,063.9 | 16.46 | **117.74** | **21.89** | 7.75 |
| Fixed-time (validation-tuned) | 5,496.4 ± 2,326.2 | 18.32 | 112.70 | 26.93 | 10.00 |

All rows summarize the same 24 stochastic test cases. DQN reduces the mean cumulative vehicle-time by **12.92%** relative to fixed-time and **3.10%** relative to max-pressure. Its improvement over fixed-time appears in 20/24 paired cases; it improves on max-pressure in 16/24 cases. DQN has slightly **lower** average throughput than max-pressure, so a claim of universally superior throughput is not supported.

**Uncertainty:** The paired test-case mean DQN-minus-fixed difference is −710 vehicle-seconds, with a 95% percentile bootstrap interval about [−1004, −428]. Against max-pressure the difference is −153 vehicle-seconds, interval about [−329, +24]. The second interval crosses zero. These are descriptive paired bootstrap intervals, not a guarantee under new networks, and 24 evaluation cases do not establish a statistically general result.

All three controllers satisfy the monitored signal and bounded-service properties in these held-out tests; all source-queue capacity checks are satisfied for this demand regime. Maximum conservation residual is below printed numerical precision (unit tests establish <10^−9), confirming the conservative numerical implementation.

![Held-out controller comparison](outputs/final/01_policy_comparison.png)

![DQN training return](outputs/final/02_dqn_learning_curve.png)

### 7.2 Overloaded demand as a deliberate counterexample

Using deterministic constant arrival demand 0.45 veh/s **on each approach**, arrival totals exceed the intersection's sustainably shareable discharge capacity. Under fixed-time and max-pressure the external virtual queues rise beyond the 45-vehicle monitoring threshold: maximum queues reach about **53.39** and **53.05** vehicles, respectively. Minimum capacity robustness is approximately **−8.39** and **−8.05** vehicles. At constant 0.22 veh/s per approach, neither policy violates the same queue threshold. This demonstrates why the CPS safety claim must specify assumptions on demand or use a probabilistic/finite-horizon formulation. The legality of signal phases remains intact under overload.

### 7.3 Independent reduced Bellman switching map

We separately solve a deterministic, aggregated **two-point-queue** system. The reduced step is 2 seconds; each queue receives constant demand (0.22 and 0.25 veh/s). A green approach can serve at most 0.56 veh/s, and switching includes approximately 6 seconds of zero-service clearance. The reduced model approximates 8-second minimum and 40-second maximum greens with a finite 22-second decision horizon. Bellman's cost-to-go compares the two currently legal actions:

$$
V_h(s)=\min_{a\in\mathcal A_{legal}(s)}\{c(s,a)+V_{h-1}(f(s,a))\};\qquad \Delta_h(s)=Q_h(s,\text{switch})-Q_h(s,\text{keep}).
$$

**Negative Δ favors switching.** The computed map displays a switching region when the queue currently being served is nearly empty and the competing red queue is sufficiently large; the zero contour moves with horizon, arrivals, timing and service parameters. This is a *derived* control comparison without a fitted policy surrogate, but **it is not the exact Bellman value for the full CTM**, because aggregation discards density-wave location and uses a coarser clearance approximation. It should not be interpreted as a proven explanation of every DQN action.

![Reduced Bellman switching boundary](outputs/final/03_bellman_switching_map.png)

### 7.4 Matched-count spatial-memory diagnostic

We constructed two physically admissible CTM initial states with **the same total stored vehicles on each approach** but with those vehicles packed (up to jam density) either near the stop line or far upstream. On a coarse 5×5 count grid (0, 4, 8, 12, 16 vehicles per approach) and a fixed legal A-green state, the trained DQN made **identical decisions in all 25 matched cases**. This negative pilot result does **not** demonstrate that spatial memory is irrelevant; it only shows that our current network and sampled states do not reveal sensitivity under this probe. A more rigorous mechanistic paper would use matched-state CTM counterfactual action values over longer horizons, test a wider set of downstream conditions and shock positions, and quantify when a full-density controller strictly outperforms a queue-only policy.

![Matched-count DQN diagnostic](outputs/final/04_rl_spatial_projection.png)

## 8. Discussion and limitations

The course implementation demonstrates a physically conservative hybrid-system simulation, a legal-action-masked learning controller, explicit independent trace monitoring, and a separate Bellman derivation. It provides **preliminary evidence** that RL can reduce total vehicle-time relative to tuned conventional controls on a limited family of demand profiles. It does **not** establish a new physical mechanism, prove safety of congestion under unknown arrivals, optimize real traffic signal law, or demonstrate DQN superiority over all queue-pressure controls.

The principal mechanistic limitation is the difference between the aggregated Bellman queues and full PDE/CTM state. Future work should formulate a small, transparent full-state optimal-control problem (or bounded-horizon exact/dynamic-programming subset), create controlled same-queue/different-wave pairs, and test whether optimal actions depend on shock-to-stop-line travel times. Other necessary steps are realistic vehicle signal phases, spillback interaction with downstream links, turning movements and intersection geometry, measurement noise/partial observability, cross-seed uncertainty, and additional demand regimes.

## 9. Reproducibility and source code

Run `python -m pytest -q` for eight checks, including CFL admissibility, conservative mass balance, phase legal actions, model reproducibility, and an overloaded-demand counterexample. Generate the experiments from scratch using:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python run_experiments.py --train-episodes 180 --eval-seeds 12 --horizon 300 --output outputs/final
python stress_test.py
```

The `run_experiments.py` program creates a PyTorch checkpoint, validation tuning scores, per-episode metrics, aggregated policy summary, Bellman map, policy projection, and PNG figures. A repeat evaluation using the saved checkpoint can be run with `--no-train` and the same arguments. Unit tests are algorithmic checks, not proof of real-world traffic correctness.

## References

1. Lighthill, M. J., & Whitham, G. B. (1955). On kinematic waves II. A theory of traffic flow on long crowded roads. *Proceedings of the Royal Society A*.
2. Richards, P. I. (1956). Shock waves on the highway. *Operations Research*.
3. Daganzo, C. F. (1994). The cell transmission model: A dynamic representation of highway traffic consistent with the hydrodynamic theory. *Transportation Research Part B*, 28(4), 269–287. https://doi.org/10.1016/0191-2615(94)90002-7
4. Varaiya, P. (2013). Max pressure control of a network of signalized intersections. *Transportation Research Part C*, 36, 177–195. https://doi.org/10.1016/j.trc.2013.08.014
5. CSCI 513 Fall 2026 HW1 (synchronous components, timed components, hybrid systems), HW2 (LTL/STL, Lyapunov control), HW3 (Markov chains, barrier functions, reinforcement learning).
6. CSCI 513 Mini-Project 2 `README.md` (formal STL monitoring of simulated controller traces), USC, Fall 2026.

---

**Authorship note:** This report is a generated draft based on the implemented code and actual numerical runs. Verify all course-specific reporting constraints and review the results before submission. If the instructor requires disclosure of AI assistance, comply with the assignment's policy.
