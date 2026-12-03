#!/usr/bin/env python3
"""Figures for INVESTIGATION.md (reads outputs/investigation/*)."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INV = ROOT / "outputs/investigation"
FIG = INV / "figures"
INK, GREY, C1, C2, C3, C4 = "#222222", "#8a8a8a", "#2a6fdb", "#e07b39", "#3a9d5d", "#8e5cc7"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def platoon():
    G = pd.read_csv(INV / "platoon_rule/case_G.csv")
    R = pd.read_csv(INV / "platoon_rule/case_R.csv")
    S = json.loads((INV / "platoon_rule/summary.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    # (a) exact boundary vs formula
    b = pd.DataFrame(S["boundaries_G"]).dropna(subset=["tau_star_exact"])
    for (n, lam), mk, col in (((40, 0.0), "o", C1), ((40, 0.22), "s", C2), ((10, 0.0), "^", C3), ((10, 0.22), "v", C4)):
        q = b[(b.n_cells == n) & (b.lam_A == lam)]
        ax[0].plot(q.tau_star_theory, q.tau_star_exact, mk, color=col, ms=6, mfc="none" if n == 10 else col,
                   label=f"{15 * n} m road, {'no' if lam == 0 else 'with'} background arrivals")
    t = np.linspace(0, 10.5, 50)
    ax[0].plot(t, t, color=GREY, lw=0.8); ax[0].plot(t, np.ceil(t), color=GREY, lw=0.8, ls=":")
    ax[0].set(xlabel="τ* from the delay balance  n_A(2L + (g_min − n_B/μ)⁺)/(n_A + n_B)  [s]",
              ylabel="exact CTM boundary: first platoon delay\nat which switching now is optimal [s]")
    ax[0].set_title("(a) Green-side platoon: the exact optimum follows\nthe delay balance (dotted: ceiling, 1 s grid)", loc="left")
    ax[0].legend(frameon=False, fontsize=7.5)
    # (b) example delta(tau) curves, 600 m road, background arrivals
    for (nA, nB), col in (((1, 4), C1), ((2, 4), C2), ((4, 4), C3), ((2, 12), C4)):
        q = G[(G.n_cells == 40) & (G.lam_A > 0) & (G.n_A == nA) & (G.n_B == nB) & (G.tau <= 20)].sort_values("tau")
        ax[1].plot(q.tau, q.delta, "-o", color=col, ms=3, lw=1.5, label=f"n_A = {nA}, n_B = {nB}")
        ax[1].plot(q.tau, q.delta_queue_view, "--", color=col, lw=1)
    ax[1].axhline(0, color=INK, lw=0.8)
    ax[1].set(xlabel="delay τ until the green approach's platoon reaches the stop line [s]",
              ylabel="Q(switch) − Q(keep)  [vehicle-s]   (< 0: switch)")
    ax[1].set_title("(b) Same counts, different positions: full state (solid)\nvs queue-only view (dashed), 600 m road", loc="left")
    ax[1].legend(frameon=False, fontsize=7.5)
    # (c) red-side platoon
    for nB, col in ((2, C1), (4, C2), (8, C3)):
        q = R[(R.n_cells == 40) & (R.lam_A > 0) & (R.n_A == 0) & (R.n_B == nB)].sort_values("tau")
        ax[2].plot(q.tau, q.delta, "-o", color=col, ms=3, lw=1.5, label=f"n_B = {nB} in a platoon")
        ax[2].plot(q.tau, q.delta_queue_view, "--", color=col, lw=1)
    ax[2].axhline(0, color=INK, lw=0.8); ax[2].axvline(5, color=GREY, lw=0.8, ls=":")
    ax[2].text(5.4, ax[2].get_ylim()[0] * 0.55, "L = 5 s", color=GREY, fontsize=8)
    ax[2].set(xlabel="delay τ_B until the red approach's platoon arrives [s]", ylabel="Q(switch) − Q(keep)  [vehicle-s]")
    ax[2].set_title("(c) Red-side platoon, empty green approach: switch\nonly within L of its arrival (dashed: queue view)", loc="left")
    ax[2].legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "fig1_platoon_rule.png", dpi=170); plt.close(fig)


def spatial():
    S = json.loads((INV / "spatial_value/summary.json").read_text())
    L = S["lengths"]
    pols = ["Fixed-time", "Max-pressure", "MPC-stopline", "MPC-uniform", "MPC-stopped", "MPC-full", "Double-DQN"]
    cols = [GREY, C2, "#c4c4c4", "#c9a24a", C4, C1, C3]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    ns = sorted(L, key=int)
    w = 0.12
    for i, (p, c) in enumerate(zip(pols, cols)):
        x = [j + (i - 3) * w for j in range(len(ns)) if p in L[ns[j]]["mean_vehicle_seconds"]]
        y = [L[n]["mean_vehicle_seconds"][p] for n in ns if p in L[n]["mean_vehicle_seconds"]]
        ax[0].bar(x, y, w * 0.92, color=c, label=p)
    ax[0].set_xticks(range(len(ns))); ax[0].set_xticklabels([f"{15 * int(n)} m" for n in ns])
    ax[0].set(xlabel="road length", ylabel="mean total vehicle-seconds (24 held-out cases)")
    ax[0].set_title("(a) Closed-loop cost by controller and road length", loc="left")
    ax[0].legend(frameon=False, fontsize=7.2, ncol=2)
    pairs = [("MPC-full - MPC-stopped", C4, "full state − stopped-queue view (same planner)"),
             ("MPC-full - MPC-stopline", "#9a9a9a", "full state − all vehicles at stop line"),
             ("MPC-stopped - Max-pressure", C2, "stopped-queue planner − max-pressure"),
             ("Double-DQN - MPC-full", C3, "committed DQN − full-state planner (150 m)")]
    for k, (key, c, lab) in enumerate(pairs):
        xs, ys, lo, hi = [], [], [], []
        for j, n in enumerate(ns):
            if key in L[n]["paired"]:
                d = L[n]["paired"][key]
                xs.append(j + (k - 1.5) * 0.15); ys.append(d["percent"])
                base = d["mean"] / d["percent"] * 100 if d["percent"] else np.nan
                lo.append(100 * d["ci95_seed_cluster"][0] / base); hi.append(100 * d["ci95_seed_cluster"][1] / base)
        ys, lo, hi = np.array(ys), np.array(lo), np.array(hi)
        ax[1].errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="o", color=c, capsize=3, label=lab)
    ax[1].axhline(0, color=INK, lw=0.8)
    ax[1].set_xticks(range(len(ns))); ax[1].set_xticklabels([f"{15 * int(n)} m" for n in ns])
    ax[1].set(xlabel="road length", ylabel="paired difference [% of the second controller]")
    ax[1].set_title("(b) Paired differences (seed-cluster bootstrap 95%)", loc="left")
    ax[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "fig2_spatial_value.png", dpi=170); plt.close(fig)


def seeds():
    S = json.loads((INV / "seed_study/summary.json").read_text())
    fig, ax = plt.subplots(figsize=(7.5, 4))
    names = ["original", "no_rate_obs", "bootstrap_truncation", "committed"]
    labels = ["as committed\n(rates observed)", "rate features\nzeroed", "bootstrap at\ntime limit", "committed\ncheckpoint"]
    for i, (v, c) in enumerate(zip(names, [C1, C2, C3, INK])):
        q = S["variants"][v]
        y = [d["minus_mp"] for d in q["per_seed"].values()]
        ax.plot(i + np.linspace(-0.12, 0.12, len(y)) if len(y) > 1 else [i], y, "o", color=c, ms=5, alpha=0.8)
        if q["ci95_fresh_run"]:
            ax.errorbar(i + 0.25, q["mean_minus_mp"], yerr=[[q["mean_minus_mp"] - q["ci95_fresh_run"][0]], [q["ci95_fresh_run"][1] - q["mean_minus_mp"]]],
                        fmt="D", color=c, capsize=3)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("DQN − max-pressure  [vehicle-s per case]")
    ax.set_title("Per training seed (dots) and expected fresh run (diamond, hierarchical 95%)", loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig3_seed_study.png", dpi=170); plt.close(fig)


def bellman():
    o = pd.read_csv(INV / "bellman/delta_original.csv", index_col=0)
    e = pd.read_csv(INV / "bellman/delta_exact.csv", index_col=0)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    vmax = float(max(abs(o.to_numpy()).max(), abs(e.to_numpy()).max()))
    for a, d, t in ((ax[0], o, "(a) as reported: queues rounded to whole vehicles\n(red-phase arrivals rounded away)"),
                    (ax[1], e, "(b) exact queues")):
        q = d.columns.astype(float)
        im = a.imshow(d.to_numpy(), origin="lower", extent=[q[0] - 1, q[-1] + 1, q[0] - 1, q[-1] + 1], cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
        a.contour(q, d.index.astype(float), d.to_numpy(), levels=[0], colors=INK, linewidths=1.2)
        a.set(xlabel="queue A [veh], A green", title=t)
    ax[0].set_ylabel("queue B [veh], B red")
    fig.colorbar(im, ax=ax, label="Q(switch) − Q(keep) [vehicle-s]")
    fig.savefig(FIG / "fig4_reduced_bellman.png", dpi=170, bbox_inches="tight"); plt.close(fig)


# Figures 5-7 (Dec 2026, second round) use the validated reference palette of the dataviz
# method: categorical blue / orange / aqua (all-pairs CVD-safe for three series) and an
# ordinal blue ramp; identity is also carried by marker shape and direct labels.
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
RAMP3 = ("#84b9f3", "#257de0", "#0f4a96")
TXT, TXT2 = "#191919", "#666666"


def rule():
    S = json.loads((INV / "arrival_rule/summary.json").read_text())
    ps = pd.read_csv(INV / "arrival_rule/platoon_states.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ns = ["10", "20", "40"]
    x = np.arange(3)
    for k, (view, col, lab) in enumerate((("full", S1, "full state"), ("stopped", S2, "stopped vehicles only"),
                                          ("stopline", S3, "all vehicles at the stop line"))):
        for kind, mk, dx in (("MPC", "o", -0.07), ("ADB", "D", 0.07)):
            y = [100 * (S["closed_loop"][n]["mean_vehicle_seconds"][f"{kind}-{view}"] / S["closed_loop"][n]["mean_vehicle_seconds"]["Max-pressure"] - 1) for n in ns]
            ax[0].plot(x + dx, y, mk, color=col, ms=8, mfc=col if kind == "MPC" else "white", mew=2, lw=0)
        ax[0].annotate(lab, (2.22, y[-1]), color=TXT, fontsize=8, va="center")
    ax[0].axhline(0, color=TXT2, lw=0.8); ax[0].text(2.12, 0.6, "max-pressure (tuned)", color=TXT2, fontsize=8)
    ax[0].plot([], [], "o", color=TXT2, ms=7, label="exact CTM planner (MPC)")
    ax[0].plot([], [], "D", color=TXT2, mfc="white", mew=2, ms=7, label="arrival-curve rule (ADB)")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    ax[0].set_xticks(x); ax[0].set_xticklabels(["150 m", "300 m", "600 m"]); ax[0].set_xlim(-0.4, 3.05)
    ax[0].set(xlabel="road length", ylabel="mean vehicle-seconds vs max-pressure [%]")
    ax[0].set_title("(a) Closed loop, 24 held-out cases: the rule tracks the exact\nplanner for every state view (colour = what the controller sees)", loc="left")
    # (b) first-action values, rule vs exact, on the matched platoon states
    lin = 5.0
    for n, col, mk, lab in ((10, S2, "s", "150 m road"), (40, S1, "o", "600 m road")):
        q = ps[ps.n_cells == n]
        ax[1].plot(q.delta, q.adb_full_delta, mk, color=col, ms=3.5, alpha=0.55, mew=0, label=lab)
    for a in (ax[1].set_xscale, ax[1].set_yscale):
        a("symlog", linthresh=lin)
    lim = [min(ps.delta.min(), ps.adb_full_delta.min()) * 1.3, max(ps.delta.max(), ps.adb_full_delta.max()) * 1.3]
    ax[1].fill_between([0, lim[1]], lim[0], 0, color="#efefef", zorder=0); ax[1].fill_between([lim[0], 0], 0, lim[1], color="#efefef", zorder=0)
    ax[1].axhline(0, color=TXT2, lw=0.8); ax[1].axvline(0, color=TXT2, lw=0.8)
    ticks = [-100, -10, 0, 10, 100]
    for setter in (ax[1].set_xticks, ax[1].set_yticks):
        setter(ticks, [str(t) for t in ticks])
    ax[1].set(xlim=lim, ylim=lim, xlabel="exact CTM planner: Q(switch) − Q(keep) [vehicle-s]",
              ylabel="arrival-curve rule: cost(switch now) − best cost(keep) [vehicle-s]")
    o = S["platoon_states"]["overall"]
    ax[1].text(0.03, 0.97, f"same action in {100 * o['adb_full_vs_exact']:.2f}% of {o['n']:,} matched-count states\n"
               f"grey quadrants: disagreement ({o['mismatches']} states, |exact Δ| ≤ {o['max_abs_exact_delta_at_mismatch']:.1f})",
               transform=ax[1].transAxes, va="top", fontsize=8, color=TXT)
    ax[1].legend(frameon=False, fontsize=8, loc="lower right")
    ax[1].set_title("(b) Platoon states of §3: the rule's switch value against\nthe exact one (symmetric log axes, linear within ±5)", loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig5_arrival_rule.png", dpi=170); plt.close(fig)


def regime():
    s = pd.read_csv(INV / "regime/summary.csv")
    labels = {0.0: "Poisson", 0.5: "half platooned", 1.0: "fully platooned"}
    # seconds saved per vehicle (CI rescaled from the delay-share interval) and share of signal delay
    s["sv"] = s.pos_value_mpc_s_per_vehicle
    s["sv_lo"] = s.pos_value_mpc_delay_ci_lo_pct / 100 * s["mean_delay_MPC-stopped_s_per_vehicle"]
    s["sv_hi"] = s.pos_value_mpc_delay_ci_hi_pct / 100 * s["mean_delay_MPC-stopped_s_per_vehicle"]
    s["sv_adb"] = s.pos_value_adb_s_per_vehicle
    metrics = (("sv", "sv_lo", "sv_hi", "sv_adb", "delay saved by knowing positions\n[s per vehicle]"),
               ("pos_value_mpc_delay_pct", "pos_value_mpc_delay_ci_lo_pct", "pos_value_mpc_delay_ci_hi_pct", "pos_value_adb_delay_pct",
                "the same, as share of the stopped-view\nplanner's signal delay [%]"))
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), sharey="row")
    main = s[s.all_red == 2]
    for row, (m, lo, hi, adb, ylab) in enumerate(metrics):
        for col, n in enumerate((10, 40)):
            a = ax[row, col]
            for b, c in zip((0.0, 0.5, 1.0), RAMP3):
                q = main[(main.n_cells == n) & (main.burst == b)].sort_values("level")
                y = q[m].to_numpy()
                a.errorbar(q.level - 0.002, y, yerr=[y - q[lo], q[hi] - y], fmt="-o", color=c, ms=6, lw=2, capsize=2.5,
                           label=f"{labels[b]} arrivals")
                a.plot(q.level + 0.002, q[adb], "D", color=c, mfc="white", mew=1.6, ms=5.5, lw=0)
            a.axhline(0, color=TXT2, lw=0.8); a.set_xlim(0.065, 0.255)
            if row == 1:
                a.set_xlabel("mean demand per approach [veh/s]  (saturation ≈ 0.25)")
            a.set_title(f"({'abcdef'[3 * row + col]}) {15 * n} m road, L = 5 s", loc="left")
        a = ax[row, 2]
        lt = s[s.level == 0.16]
        for b, c in ((0.0, RAMP3[0]), (1.0, RAMP3[2])):
            for n, mk, ls in ((10, "s", "--"), (40, "o", "-")):
                q = lt[(lt.n_cells == n) & (lt.burst == b)].sort_values("lost_time_s")
                y = q[m].to_numpy()
                a.errorbar(q.lost_time_s, y, yerr=[y - q[lo], q[hi] - y], fmt=mk, ls=ls, color=c, ms=6, lw=2, capsize=2.5)
                a.annotate(f"{labels[b].split()[-1]}, {15 * n} m", (q.lost_time_s.iloc[-1] + 0.25, y[-1]), color=TXT, fontsize=8, va="center")
        a.axhline(0, color=TXT2, lw=0.8); a.set_xlim(3.5, 13.2)
        if row == 1:
            a.set_xlabel("lost time per switch L = yellow + all-red [s]")
        a.set_title(f"({'abcdef'[3 * row + 2]}) lost time, demand 0.16 veh/s", loc="left")
        ax[row, 0].set_ylabel(ylab)
    h, l = ax[0, 1].get_legend_handles_labels()
    ax[0, 1].legend(h, l, frameon=False, fontsize=8, loc="upper right", title="arrival burstiness (colour)", title_fontsize=8)
    from matplotlib.lines import Line2D
    ax[0, 0].legend([Line2D([], [], color=TXT2, marker="o", lw=2), Line2D([], [], color=TXT2, marker="D", mfc="white", mew=1.6, lw=0)],
                    ["exact planner: stopped view − full state (95% CI, 12 seeds)", "arrival-curve rule, same difference"],
                    frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "fig6_regime_map.png", dpi=170); plt.close(fig)


def distill():
    S = json.loads((INV / "distill/summary.json").read_text())
    seed = json.loads((INV / "seed_study/summary.json").read_text())
    dag = pd.read_csv(INV / "distill/dagger.csv")
    ref = S["references"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw=dict(width_ratios=[1.5, 1]))
    rows = [("max-pressure (tuned)", [ref["Max-pressure"]], TXT2, "s"),
            ("committed DQN", [ref["Double-DQN"]], TXT2, "o"),
            ("DQN, rate features zeroed (10 seeds)", [v["mean"] for v in seed["variants"]["no_rate_obs"]["per_seed"].values()], TXT2, "o"),
            ("student, positions hidden (3 seeds)", list(S["students"]["counts"]["per_init_seed"].values()), S2, "D"),
            ("exact planner, stopped view", [ref["MPC-stopped"]], S2, "s"),
            ("student, DQN inputs (3 seeds)", list(S["students"]["full"]["per_init_seed"].values()), S1, "D"),
            ("exact planner, full state (teacher)", [ref["MPC-full"]], S1, "s")]
    for i, (lab, vals, col, mk) in enumerate(rows):
        yy = np.full(len(vals), len(rows) - 1 - i, dtype=float) + (np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else 0)
        ax[0].plot(vals, yy, mk, color=col, ms=7, mfc=col if mk == "s" else "white", mew=1.8, alpha=0.9)
        if len(vals) > 1:
            ax[0].plot([np.mean(vals)] * 2, [len(rows) - 1 - i - 0.25, len(rows) - 1 - i + 0.25], color=col, lw=2)
    ax[0].set_yticks(range(len(rows))); ax[0].set_yticklabels([r[0] for r in rows][::-1], fontsize=8.5)
    ax[0].set_xlabel("mean vehicle-seconds, 24 held-out cases (150 m)  —  lower is better")
    ax[0].set_title("(a) The DQN's network can learn to use positions when the\ntraining signal is the planner's action (bar: mean over seeds)", loc="left")
    ax[0].grid(axis="x", color="#e6e6e6", lw=0.8); ax[0].set_axisbelow(True)
    for kind, col, mk, lab in (("full", S1, "o", "DQN inputs"), ("counts", S2, "s", "positions hidden")):
        g = dag.assign(rounds=dag.iteration - 1)[dag.student == kind].groupby("rounds").on_policy_agreement
        m, lo, hi = g.mean(), g.min(), g.max()
        ax[1].fill_between(m.index, lo, hi, color=col, alpha=0.15, lw=0)
        ax[1].plot(m.index, m, "-" + mk, color=col, lw=2, ms=6)
        ax[1].annotate(lab, (m.index[-1] + 0.1, m.iloc[-1]), color=TXT, fontsize=8, va="center")
    ax[1].set_xlim(-0.3, dag.iteration.max() + 0.4); ax[1].set_xticks(range(dag.iteration.max()))
    ax[1].set(xlabel="DAgger rounds of the student's own states already trained on",
              ylabel="agreement with the teacher on the\nstudent's own decision states")
    ax[1].set_title("(b) Imitation accuracy (band: range over 3 seeds)", loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig7_planner_imitation.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    import sys
    which = sys.argv[1:] or ["platoon", "spatial", "seeds", "bellman", "rule", "regime", "distill"]
    for w in which:
        globals()[w]()
        print("made", w)
