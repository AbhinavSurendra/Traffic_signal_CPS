"""Interactive results explorer for the traffic-signal CPS study.

Run from the repository root:

    python -m pip install -r requirements-dashboard.txt
    streamlit run dashboard/app.py

Reads only the committed CSV/JSON in outputs/ (no simulation, no torch needed).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "outputs" / "final"
INV = ROOT / "outputs" / "investigation"

st.set_page_config(page_title="Traffic signal CPS results", layout="wide")


@st.cache_data
def csv(path: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / path)


@st.cache_data
def jsn(path: str):
    return json.loads((ROOT / path).read_text())


def note(text: str):
    st.caption(text)


# --------------------------------------------------------------------------- pages
def page_overview():
    st.title("Learning and physics for traffic-signal control")
    st.write(
        "Compressed results of a CSCI 513 study: a Godunov/LWR cell-transmission model of a "
        "signalized intersection, a timed-automaton signal, legal-action-masked Double DQN, "
        "tuned baselines, and independent physical theory/planners. Pick a section on the left."
    )
    summ = csv("outputs/final/policy_summary.csv").set_index("policy")
    boot = jsn("outputs/final/paired_bootstrap.json")
    c = st.columns(4)
    c[0].metric("Double-DQN vehicle-s", f"{summ.loc['Double-DQN','mean_vehicle_seconds']:.0f}")
    c[1].metric("Max-pressure vehicle-s", f"{summ.loc['Max-pressure','mean_vehicle_seconds']:.0f}")
    mp = boot["Max-pressure"]
    c[2].metric("DQN vs pressure (committed ckpt)", f"{mp['percent_improvement']:.1f}%",
                help=f"95% CI on difference: [{mp['bootstrap_ci_low']:.0f}, {mp['bootstrap_ci_high']:.0f}] veh-s — crosses zero")
    seeds = jsn("outputs/investigation/seed_study/summary.json")
    c[3].metric("Seeds trained", len(seeds["training_seeds"]))
    st.subheader("What is and is not established")
    st.markdown(
        "- **Established (tested intersection):** conservation, signal-legality and finite-trace monitors hold; "
        "the rate-free DQN reduces mean vehicle-time vs the pressure baseline across ten training seeds.\n"
        "- **Physics:** a two-plan threshold τ* predicts the switch boundary; positions matter through stop-line arrival times.\n"
        "- **Not established:** statistical superiority of the original checkpoint (CI crosses zero), safety for arbitrary arrivals, "
        "calibrated Q-values, or generalisation beyond the two-intersection scope."
    )
    note("Costs are vehicle-seconds in the modeled system, not pure delay. This is a research prototype, not a certified controller.")


def page_policies():
    st.header("Isolated intersection: policy comparison")
    em = csv("outputs/final/episode_metrics.csv")
    prof = st.radio("Demand profile", ["all"] + sorted(em.profile.unique()), horizontal=True)
    d = em if prof == "all" else em[em.profile == prof]
    left, right = st.columns(2)
    agg = d.groupby("policy").total_vehicle_seconds.agg(["mean", "std", "count"]).reset_index()
    agg["sem"] = agg["std"] / np.sqrt(agg["count"])
    fig = px.bar(agg, x="policy", y="mean", error_y="sem", color="policy",
                 labels={"mean": "mean total vehicle-seconds"})
    fig.update_layout(showlegend=False, title="Mean cost (± s.e.m.)")
    left.plotly_chart(fig, width="stretch")
    fig = px.box(d, x="policy", y="total_vehicle_seconds", color="policy", points="all",
                 hover_data=["seed", "profile"])
    fig.update_layout(showlegend=False, title="Per-episode distribution")
    right.plotly_chart(fig, width="stretch")

    st.subheader("Paired bootstrap (DQN minus baseline)")
    boot = jsn("outputs/final/paired_bootstrap.json")
    rows = [dict(baseline=k, **v) for k, v in boot.items()]
    fig = go.Figure()
    for r in rows:
        fig.add_trace(go.Scatter(x=[r["bootstrap_ci_low"], r["bootstrap_ci_high"]], y=[r["baseline"]] * 2,
                                 mode="lines", line=dict(width=6), showlegend=False))
        fig.add_trace(go.Scatter(x=[r["mean_difference_vehsec"]], y=[r["baseline"]], mode="markers",
                                 marker=dict(size=12, color="black"), showlegend=False))
    fig.add_vline(x=0, line_dash="dash")
    fig.update_layout(xaxis_title="vehicle-s difference (negative favors DQN)", height=250)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame(rows).set_index("baseline"))

    st.subheader("Training curve (committed 180-episode run)")
    tr = csv("outputs/final/training.csv")
    w = st.slider("Smoothing window (episodes)", 1, 30, 10)
    tr["smoothed"] = tr.reward.rolling(w, min_periods=1).mean()
    fig = px.line(tr, x="episode", y=["reward", "smoothed"])
    st.plotly_chart(fig, width="stretch")

    st.subheader("Training-seed study (10 seeds)")
    s = jsn("outputs/investigation/seed_study/summary.json")
    rows = []
    for var, v in s["variants"].items():
        for seed, m in v["per_seed"].items():
            rows.append(dict(variant=var, seed=seed, percent_vs_pressure=m["percent_vs_mp"], mean=m["mean"]))
    sd = pd.DataFrame(rows)
    fig = px.strip(sd, x="variant", y="percent_vs_pressure", color="variant", hover_data=["seed", "mean"])
    fig.add_hline(y=0, line_dash="dash")
    fig.update_layout(yaxis_title="% vs max-pressure (negative = better)", showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(sd.groupby("variant").percent_vs_pressure.describe())


def page_bellman():
    st.header("Reduced Bellman switching map")
    bd = csv("outputs/final/03_bellman_delta.csv").set_index("queue_B")
    fig = px.imshow(bd.values, x=[str(c) for c in bd.columns], y=[str(i) for i in bd.index],
                    color_continuous_scale="RdBu_r", color_continuous_midpoint=0, origin="lower",
                    labels=dict(x="queue A (veh)", y="queue B (veh)", color="Δ = Q(switch) − Q(keep)"))
    st.plotly_chart(fig, width="stretch")
    note("Δ > 0 favors keeping the green; Δ < 0 favors switching. Reduced two-point-queue deterministic solver, "
         "not the optimal value of the full spatial CTM.")
    st.subheader("Original vs exact-queue reduction")
    a, b = csv("outputs/investigation/bellman/delta_original.csv"), csv("outputs/investigation/bellman/delta_exact.csv")
    c1, c2 = st.columns(2)
    for col, df, name in [(c1, a, "original (binned)"), (c2, b, "exact queues")]:
        df = df.set_index(df.columns[0])
        col.plotly_chart(px.imshow(df.values, x=[str(c) for c in df.columns], y=[str(i) for i in df.index],
                                   color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
                                   origin="lower", title=name), width="stretch")


def page_platoon():
    st.header("Platoon rule: when should the signal switch?")
    st.write("Matched-count free-flow platoon of A vehicles approaching at arrival time τ while B has a queue. "
             "Full-CTM counterfactual gap vs the queue-only view, and the two-plan threshold τ*.")
    g = csv("outputs/investigation/platoon_rule/case_G.csv")
    cols = st.columns(5)
    sel = {}
    for col, k in zip(cols, ["n_A", "n_B", "lam_A", "lam_B", "n_cells"]):
        sel[k] = col.selectbox(k, sorted(g[k].unique()), index=0)
    d = g
    for k, v in sel.items():
        d = d[d[k] == v]
    d = d.sort_values("tau")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.tau, y=d.delta, name="full CTM Δ", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=d.tau, y=d.delta_queue_view, name="queue-only Δ", mode="lines", line=dict(dash="dot")))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    if len(d):
        fig.add_vline(x=float(d.tau_star_theory.iloc[0]), line_color="crimson",
                      annotation_text="theory τ*", annotation_position="top")
    fig.update_layout(xaxis_title="platoon arrival time τ (s)", yaxis_title="Δ = J(switch) − J(keep)")
    st.plotly_chart(fig, width="stretch")
    note("Δ > 0 means keeping is cheaper. The sign change in the full-CTM curve is the numerical boundary; "
         "the red line is the independently derived τ*.")
    summ = jsn("outputs/investigation/platoon_rule/summary.json")
    with st.expander("Summary JSON"):
        st.json(summ)


def page_landscape():
    st.header("Theory vs CTM vs learned policy on common states")
    st.write("Cost-sign convention: Δ negative favors switching. DQN gap = −50·(Q_switch − Q_keep) in cost units. "
             "Imitation students give classification scores, not calibrated values.")
    L = csv("outputs/investigation/final_diagnostics/landscape.csv")
    panel = st.selectbox("Panel", sorted(L.panel.unique()))
    d = L[L.panel == panel]
    gap_cols = [c for c in ["theory_gap", "ctm_gap", "discounted_ctm_gap", "adb_gap", "count_gap", "dqn_gap"] if c in d]
    if d.a.notna().any():
        c = st.columns(3)
        a = c[0].selectbox("green mass a", sorted(d.a.dropna().unique()))
        b = c[1].selectbox("opposing queue b", sorted(d[d.a == a].b.dropna().unique()))
        ages = sorted(d[(d.a == a) & (d.b == b)].age.unique())
        age = c[2].selectbox("green age (s)", ages)
        s = d[(d.a == a) & (d.b == b) & (d.age == age)].sort_values("tau")
        fig = go.Figure()
        names = dict(theory_gap="two-plan theory", ctm_gap="CTM enumeration", discounted_ctm_gap="CTM (γ=0.995)",
                     adb_gap="ADB Bellman", count_gap="count-only Bellman", dqn_gap="DQN")
        for col in gap_cols:
            fig.add_trace(go.Scatter(x=s.tau, y=s[col], name=names[col], mode="lines+markers"))
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.update_layout(xaxis_title="platoon arrival time τ (s)", yaxis_title="first-action gap (cost units)")
        st.plotly_chart(fig, width="stretch")
    st.subheader("Agreement on the whole panel")
    pair = st.selectbox("Compare", [c for c in gap_cols if c != "ctm_gap"], index=0)
    sub = d.dropna(subset=["ctm_gap", pair])
    if len(sub):
        fig = px.scatter(sub, x="ctm_gap", y=pair, color="state" if len(sub) < 40 else None,
                         labels={"ctm_gap": "CTM Δ", pair: f"{pair} Δ"})
        lim = [min(sub.ctm_gap.min(), sub[pair].min()), max(sub.ctm_gap.max(), sub[pair].max())]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color="gray"), name="y=x"))
        fig.add_hline(y=0); fig.add_vline(x=0)
        st.plotly_chart(fig, width="stretch")
        agree = (np.sign(sub.ctm_gap) == np.sign(sub[pair])).mean()
        st.metric(f"Sign agreement with CTM ({pair})", f"{agree:.1%}", help=f"n = {len(sub)} states")
    st.subheader("Boundaries")
    st.dataframe(csv("outputs/investigation/final_diagnostics/boundaries.csv"))
    st.subheader("Independent value gaps (Monte Carlo vs network)")
    st.dataframe(csv("outputs/investigation/final_diagnostics/value_gaps.csv"))


def page_inlet():
    st.header("Inlet admission counterfactuals: why the action flips")
    st.write("Keep-first vs switch-first winning schedules. The gap is the integrated difference in cumulative departures; "
             "'metered' imposes an artificial 4 s inlet cap, 'blocked' relocates the congested slab.")
    t = csv("outputs/investigation/final_diagnostics/inlet_trajectories.csv")
    c = st.columns(3)
    dem = c[0].selectbox("demand", sorted(t.demand.unique()))
    hor = c[1].selectbox("horizon (s)", sorted(t.horizon.unique()))
    view = c[2].selectbox("view", sorted(t.view.unique()))
    d = t[(t.demand == dem) & (t.horizon == hor) & (t.view == view)]
    agg = d.groupby(["first", "t"]).agg(f_out=("f_out", "sum"), f_in=("f_in", "sum"),
                                        departed=("departed_before", "sum"),
                                        source=("source", "sum"), mass=("road_mass", "sum"),
                                        cost=("cost_through_step", "max")).reset_index()
    agg["plan"] = agg["first"].map({0: "keep-first", 1: "switch-first"})
    metric = st.selectbox("Series", ["departed", "f_out", "f_in", "source", "mass", "cost"],
                          format_func=lambda k: dict(departed="cumulative departures", f_out="stop-line flux",
                                                     f_in="admitted inlet flux", source="source queue",
                                                     mass="on-road mass", cost="integrated cost")[k])
    st.plotly_chart(px.line(agg, x="t", y=metric, color="plan"), width="stretch")
    piv = agg.pivot(index="t", columns="plan", values="departed")
    if {"keep-first", "switch-first"} <= set(piv.columns):
        diff = piv["keep-first"] - piv["switch-first"]
        st.plotly_chart(px.area(diff.rename("D_keep − D_switch"), title="D_keep − D_switch (discharge advantage of keeping)"),
                        width="stretch")
    st.dataframe(csv("outputs/investigation/final_diagnostics/inlet_audit.csv"))


def page_network():
    st.header("Two connected intersections")
    base = "outputs/investigation/network_transfer"
    st.subheader("Mean network vehicle-time by policy")
    m = csv(f"{base}/study/means.csv")
    reg = st.radio("Regime", sorted(m.regime.unique()), horizontal=True, index=2)
    agg = m[m.regime == reg].groupby("policy").vehicle_time.agg(["mean", "std", "count"]).reset_index().sort_values("mean")
    agg["sem"] = agg["std"] / np.sqrt(agg["count"])
    st.plotly_chart(px.bar(agg, x="policy", y="mean", error_y="sem", color="policy"), width="stretch")

    st.subheader("Heavy-demand traces")
    traces = {"ADB": "heavy_adb_trace.csv", "Rate-free DQN (513)": "heavy_rate_free_513_trace.csv",
              "Fixed offset": "heavy_fixed_offset_trace.csv", "Receiving-aware": "heavy_receiving_trace.csv"}
    name = st.selectbox("Policy", list(traces))
    tr = csv(f"{base}/study/{traces[name]}")
    cols = st.columns(2)
    cols[0].plotly_chart(px.line(tr, x="t", y=["mass_A1", "mass_B1", "mass_A2", "mass_B2"],
                                 title="Road mass per approach"), width="stretch")
    cols[1].plotly_chart(px.line(tr, x="t", y=["receiving", "send", "transfer"],
                                 title="Shared-link supply/demand/flux"), width="stretch")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tr.t, y=tr.green_1, name="J1 green", line_shape="hv"))
    fig.add_trace(go.Scatter(x=tr.t, y=tr.green_2 * 0.9, name="J2 green", line_shape="hv"))
    fig.update_layout(title="Green indicators", yaxis=dict(range=[-0.1, 1.3]))
    st.plotly_chart(fig, width="stretch")
    st.metric("Seconds with blocked transfer", int(tr.blocked.sum()))

    st.subheader("Space-time density benchmarks")
    kind = st.radio("Benchmark", ["free_platoon", "spillback"], horizontal=True)
    dens = csv(f"{base}/benchmarks/{kind}_density.csv")
    link = st.selectbox("Approach", ["A1", "B1", "A2", "B2"])
    z = dens[[c for c in dens.columns if c.startswith(link + "_")]].values
    st.plotly_chart(px.imshow(z.T, x=dens.t, aspect="auto", origin="lower", color_continuous_scale="Viridis",
                              labels=dict(x="t (s)", y="cell (upstream→stop line)", color="ρ")),
                    width="stretch")

    st.subheader("Downstream-capacity counterfactuals")
    cf = csv(f"{base}/counterfactuals/counterfactuals.csv")
    p = st.selectbox("panel", sorted(cf.panel.unique()))
    cc = cf[cf.panel == p]
    ycols = [c for c in ["network_gap", "local_on_network_gap", "isolated_gap", "adb_gap", "theory_gap"] if c in cc]
    cc = cc.assign(case=cc.apply(lambda r: f"a={r.a:g}, b={r.b:g}, τ={r.tau:g}, {r.supply}", axis=1))
    st.plotly_chart(px.bar(cc, x="case", y=ycols, barmode="group"), width="stretch")
    note("Negative favors switching. Same local observation, different downstream supply: a local-only policy cannot see the difference.")


def page_learning():
    st.header("Physics-guided learning factorial (J1 learns, J2 fixed)")
    base = "outputs/investigation/network_learning/diagnostics"
    fc = csv(f"{base}/factorial_contrasts.csv")
    metric = st.selectbox("Metric", sorted(fc.metric.unique()))
    d = fc[fc.metric == metric]
    fig = go.Figure()
    for i, (idx, r) in enumerate(d.iterrows()):
        label = f"{r.effect} @ {r.rate}"
        fig.add_trace(go.Scatter(x=[r.lo, r.hi], y=[label] * 2, mode="lines", line=dict(width=5), showlegend=False))
        fig.add_trace(go.Scatter(x=[r["mean"]], y=[label], mode="markers", marker=dict(size=9, color="black"), showlegend=False))
    fig.add_vline(x=0, line_dash="dash")
    fig.update_layout(height=max(350, 22 * len(d)), xaxis_title="effect (cost units)")
    st.plotly_chart(fig, width="stretch")
    st.subheader("Held-out network cost by policy")
    h = csv(f"{base}/heldout.csv")
    rate = st.radio("Arrival rate", sorted(h.rate.unique()), horizontal=True)
    agg = h[h.rate == rate].groupby("policy").network_cost.mean().reset_index().sort_values("network_cost")
    st.plotly_chart(px.bar(agg, x="policy", y="network_cost", color="policy"), width="stretch")
    st.subheader("Policy responses on constructed states")
    r = csv(f"{base}/responses.csv")
    pan = st.selectbox("Panel", sorted(r.panel.unique()))
    rr = r[r.panel == pan]
    st.plotly_chart(px.scatter(rr, x="network_gap", y="reward_gap", color="policy", hover_data=["case", "seed"],
                               title="Learned reward gap vs network CTM gap"), width="stretch")


def page_regime():
    st.header("Regime map: value of positional information")
    s = csv("outputs/investigation/regime/summary.csv")
    metric = st.selectbox("Metric", ["pos_value_mpc_pct", "pos_value_adb_pct", "plan_value_pct"])
    x, y = st.columns(2)
    xa = x.selectbox("x", ["level", "burst", "all_red", "lost_time_s"], index=0)
    ya = y.selectbox("y", ["burst", "level", "all_red", "lost_time_s"], index=0)
    pv = s.pivot_table(index=ya, columns=xa, values=metric, aggfunc="mean")
    st.plotly_chart(px.imshow(pv.values, x=[str(c) for c in pv.columns], y=[str(i) for i in pv.index],
                              color_continuous_scale="Viridis", origin="lower",
                              labels=dict(x=xa, y=ya, color=metric)), width="stretch")
    st.dataframe(s)


def page_live():
    st.header("Live signal simulation")
    st.write("Runs the actual CTM intersection and signal automaton for 300 s under the chosen policy and animates it. "
             "Vehicles are placed from the cell densities; open squares are the off-road source queue. "
             "Pick two policies to watch them handle the **same** random arrivals side by side.")
    from sim_view import POLICY_NAMES, build_figure, run_episode
    c = st.columns([2, 1, 1, 1])
    pols = c[0].multiselect("Policies (1–2)", POLICY_NAMES, default=POLICY_NAMES[:2], max_selections=2)
    profile = c[1].selectbox("Demand profile", ["variable", "wave", "constant", "platoon"])
    seed = c[2].number_input("Seed", 0, 10_000, 2101, help="2101–2112 are the held-out test seeds of the committed run")
    speed = c[3].select_slider("Playback", ["slow", "normal", "fast"], value="normal")
    demand = None
    if profile in ("constant", "platoon"):
        d = st.columns(2)
        hi = 0.5 if profile == "platoon" else 0.56
        demand = (d[0].slider("Arrival rate A (veh/s)", 0.05, hi, 0.25, 0.01),
                  d[1].slider("Arrival rate B (veh/s)", 0.05, hi, 0.20, 0.01))
    if not pols:
        st.info("Choose at least one policy.")
        return
    runs = {p: _cached_run(p, int(seed), profile, demand) for p in pols}
    ms = dict(slow=220, normal=110, fast=45)[speed]
    st.plotly_chart(build_figure(runs, step=1, ms=ms), width="stretch")
    note("Signal heads: green = serving, yellow = clearing, red = stopped (all-red is red for both). "
         "Green lasts 8–40 s; yellow 3 s and all-red 2 s are fixed. Yellow is modeled as zero discharge.")

    rows, tl = [], []
    for name, r in runs.items():
        last = r[-1]
        sw = sum(1 for a, b in zip(r[:-1], r[1:]) if a["phase"] in (0, 3) and b["phase"] in (1, 4))
        rows.append({"policy": name, "vehicle-seconds": round(last["vs"]), "exited": int(last["dep"].sum()),
                     "arrived": int(last["arr"].sum()), "end in system": round(last["in_system"], 1), "switches": sw})
        for x in r:
            tl.append(dict(policy=name, t=x["t"], in_system=x["in_system"], phase=x["phase"],
                           queue_A=x["queue"][0], queue_B=x["queue"][1]))
    st.subheader("Outcome of this run")
    st.dataframe(pd.DataFrame(rows).set_index("policy"), width="stretch")
    tl = pd.DataFrame(tl)
    a, b = st.columns(2)
    a.plotly_chart(px.line(tl, x="t", y="in_system", color="policy", title="Vehicles in system"), width="stretch")
    sig = tl.assign(green=np.where(tl.phase == 0, "A green", np.where(tl.phase == 3, "B green", "clearing")))
    fig = px.scatter(sig, x="t", y="policy", color="green", title="Signal timeline",
                     color_discrete_map={"A green": "#1f77b4", "B green": "#ff7f0e", "clearing": "#999999"})
    fig.update_traces(marker=dict(symbol="square", size=7))
    b.plotly_chart(fig, width="stretch")


def page_decide():
    import time
    from sim_view import POLICY_NAMES, LiveSession, single_figure
    st.header("Live decisions")
    st.write("The policy chooses **keep** or **switch** every second from the current state; nothing is precomputed. "
             "Change the policy or the arrival rates while it runs, or override the signal, and watch it respond. "
             "Switching is only possible when the automaton allows it (8–40 s green, never during yellow/all-red).")
    ss = st.session_state
    c = st.columns([2, 1, 1, 1])
    pol = c[0].selectbox("Policy making the decisions", POLICY_NAMES, key="live_policy")
    speed = c[1].select_slider("Ticks per second", [1, 2, 4, 8], value=4, key="live_speed")
    seed = c[2].number_input("Seed", 0, 10_000, 2101, key="live_seed")
    override = c[3].radio("Override", ["none", "force switch", "force keep"], key="live_override",
                          help="Applied only when the signal automaton says the action is legal.")
    d = st.columns(2)
    da = d[0].slider("Arrival rate A (veh/s)", 0.02, 0.56, 0.25, 0.01, key="live_da")
    db = d[1].slider("Arrival rate B (veh/s)", 0.02, 0.56, 0.20, 0.01, key="live_db")

    if "live" not in ss or ss.get("live_seed_used") != seed:
        ss.live, ss.live_seed_used, ss.running = LiveSession(pol, int(seed), (da, db)), seed, False
    live = ss.live
    live.set_policy(pol)
    live.set_demand(da, db)

    b = st.columns(5)
    if b[0].button("▶ Start", disabled=ss.running, width="stretch"):
        ss.running = True
    if b[1].button("⏸ Pause", disabled=not ss.running, width="stretch"):
        ss.running = False
    if b[2].button("⏭ Step 1 s", width="stretch"):
        ss.running = False
        live.step(override)
    if b[3].button("⏩ +10 s", width="stretch"):
        ss.running = False
        for _ in range(10):
            live.step(override)
    if b[4].button("↺ Reset", width="stretch"):
        ss.live, ss.running = LiveSession(pol, int(seed), (da, db)), False
        st.rerun()

    # Every element gets its own permanent slot that is overwritten with the same element type each tick,
    # so the browser updates it in place instead of tearing down and rebuilding it (that caused the blinking).
    left, right = st.columns([3, 2])
    fig_slot = left.empty()
    m = right.columns(3)
    m_action, m_phase, m_legal = m[0].empty(), m[1].empty(), m[2].empty()
    why_slot = right.empty()
    q = right.columns(2)
    q_keep, q_switch = q[0].empty(), q[1].empty()
    chart_slot = right.empty()
    log_box = st.expander("Decision log", expanded=False)
    log_slot = log_box.empty()
    cfg = {"displayModeBar": False, "staticPlot": True}

    def draw(refresh_log=False):
        row = live.rows[-1]
        fig = single_figure(row, title=live.policy_name)
        fig.update_layout(uirevision="live")
        fig_slot.plotly_chart(fig, width="stretch", key="live_fig", config=cfg)
        last = live.log[-1] if live.log else None
        m_action.metric("Last decision", last["action"] if last else "–")
        m_phase.metric("Phase", last["phase"] if last else "–")
        m_legal.metric("Legal", last["legal"] if last else "–")
        why_slot.caption(last["why"] if last else "Press Start or Step to let the policy act.")
        has_q = bool(last) and last["q_keep"] is not None
        q_keep.metric("Q(keep)", f"{last['q_keep']:.2f}" if has_q else "–")
        q_switch.metric("Q(switch)", f"{last['q_switch']:.2f}" if has_q else "–",
                        delta=f"{last['q_switch'] - last['q_keep']:+.2f} vs keep" if has_q else None)
        f = go.Figure()
        if live.log:
            h = pd.DataFrame(live.log[-90:])
            if has_q:
                f.add_trace(go.Scatter(x=h.t, y=h.q_keep, name="Q(keep)"))
                f.add_trace(go.Scatter(x=h.t, y=h.q_switch, name="Q(switch)"))
            else:
                f.add_trace(go.Scatter(x=[r["t"] for r in live.rows[-90:]], y=[r["in_system"] for r in live.rows[-90:]],
                                       name="vehicles in system"))
            for t_sw in h.t[h.action == "SWITCH"]:
                f.add_vline(x=t_sw, line_dash="dot", line_color="crimson")
        f.update_layout(height=260, margin=dict(l=0, r=0, t=25, b=0), uirevision="live",
                        title="Recent values (red lines = switch requests)", legend=dict(orientation="h", y=-0.2))
        chart_slot.plotly_chart(f, width="stretch", key="live_chart", config=cfg)
        if refresh_log and live.log:
            log_slot.dataframe(pd.DataFrame(live.log[::-1][:300]), width="stretch", hide_index=True)

    draw(refresh_log=True)
    if ss.running:
        while ss.running and live.env.t < 1200:
            live.step(override)
            draw(refresh_log=live.env.t % 20 == 0)   # the table is re-sent only occasionally
            time.sleep(1.0 / speed)
        ss.running = False
        st.rerun()
    note("Demand here is a constant Poisson rate per approach (the training distribution used variable and wave profiles), "
         "so the DQN is being run somewhat off its training distribution. Q-values are the network's own estimates, not an independent value.")


@st.cache_data(show_spinner="Simulating…")
def _cached_run(policy, seed, profile, demand):
    from sim_view import run_episode
    return run_episode(policy, seed, profile, demand, 300)


PAGES = {
    "Live decisions": page_decide,
    "Live signal simulation": page_live,
    "Overview": page_overview,
    "Policy comparison": page_policies,
    "Bellman switching map": page_bellman,
    "Platoon rule": page_platoon,
    "Theory vs CTM vs DQN": page_landscape,
    "Inlet counterfactuals": page_inlet,
    "Connected intersections": page_network,
    "Learning factorial": page_learning,
    "Regime map": page_regime,
}
choice = st.sidebar.radio("Section", list(PAGES))
st.sidebar.caption("Data: committed outputs/ on this branch. No simulation is run here.")
PAGES[choice]()
