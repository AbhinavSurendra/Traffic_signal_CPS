#!/usr/bin/env python3
"""Build vector figures for the manuscript from the saved experiment artifacts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/investigation"
FIGURES = Path(__file__).resolve().parent / "figures"
BLUE, ORANGE, TEAL = "#17639a", "#b74a13", "#137f74"
INK, GREY = "#222222", "#686868"
DELTA = r"$Q(\mathrm{switch})-Q(\mathrm{keep})$ [veh-s]"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
})


def summary(study):
    return json.loads((DATA / study / "summary.json").read_text())


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def seed_study():
    variants = summary("seed_study")["variants"]
    names = ("original", "no_rate_obs", "bootstrap_truncation", "committed")
    labels = ("Original recipe", "Rates zeroed", "Time-limit bootstrap", "Committed checkpoint")
    fig, ax = plt.subplots(figsize=(6.5, 2.55), layout="constrained")
    for i, (name, color) in enumerate(zip(names, (BLUE, TEAL, ORANGE, INK))):
        record = variants[name]
        effects = [v["minus_mp"] for v in record["per_seed"].values()]
        offsets = np.linspace(-0.18, 0.03, len(effects)) if len(effects) > 1 else [0]
        ax.scatter(effects, i + np.asarray(offsets), color=color, s=18)
        if record["ci95_fresh_run"]:
            lo, hi = record["ci95_fresh_run"]
            mean = record["mean_minus_mp"]
            ax.errorbar(mean, i + .22, xerr=[[mean - lo], [hi - mean]], fmt="D",
                        color=color, markersize=4, capsize=2)
    ax.axvline(0, color=GREY, linewidth=0.8)
    ax.set(yticks=range(len(labels)), yticklabels=labels,
           xlabel="DQN minus tuned pressure [veh-s per case]", ylim=(3.45, -.48))
    save(fig, "seed_study")


def reduced_bellman():
    tables = [pd.read_csv(DATA / "bellman" / f"delta_{version}.csv", index_col=0)
              for version in ("original", "exact")]
    limit = max(np.abs(table.to_numpy()).max() for table in tables)
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True,
                             figsize=(6.5, 2.75), layout="constrained")
    for ax, data, label in zip(axes, tables, ("(a) Whole-vehicle rounding", "(b) Fractional queues")):
        x = data.columns.astype(float).to_numpy()
        y = data.index.to_numpy()
        values = data.to_numpy()
        heat = ax.pcolormesh(x, y, values, cmap="RdBu_r", vmin=-limit, vmax=limit,
                             shading="nearest", rasterized=False)
        row, col = np.where(values < 0)
        ax.scatter(x[col], y[row], s=12, facecolor="none", edgecolor=INK, linewidth=0.85)
        ax.set(title=label, xlabel="Green queue [veh]", xticks=np.arange(0, 19, 4),
               yticks=np.arange(0, 19, 4))
    axes[0].set_ylabel("Red queue [veh]")
    colorbar = fig.colorbar(heat, ax=axes, label=DELTA, shrink=.9)
    colorbar.solids.set_rasterized(False)
    save(fig, "reduced_bellman")


def platoon_rule():
    green = pd.read_csv(DATA / "platoon_rule/case_G.csv")
    red = pd.read_csv(DATA / "platoon_rule/case_R.csv")
    boundary = (green[green.switch_full]
                .groupby(["n_cells", "lam_A", "n_A", "n_B"], as_index=False)
                .agg(tau=("tau", "min"), theory=("tau_star_theory", "first")))
    fig, axes = plt.subplot_mosaic([["a", "b"], ["a", "c"]], figsize=(6.5, 4.55),
                                   layout="constrained", width_ratios=[1, 1.12])
    ax = axes["a"]
    x = np.linspace(0, 10, 501)
    ax.step(x, np.floor(x) + 1, where="post", linewidth=0.8, color=GREY, linestyle="--")
    for (cells, rate), group in boundary.groupby(["n_cells", "lam_A"]):
        ax.scatter(group.theory, group.tau, marker="o" if cells == 10 else "s",
                   facecolor=BLUE if rate == 0 else "none", edgecolor=BLUE if rate == 0 else ORANGE,
                   s=25, linewidth=0.85,
                   label=f"{15 * cells} m, {'zero' if rate == 0 else 'with'} background")
    ax.set(title="(a) Green-side crossover", xlabel=r"Analytical threshold $\tau^*$ [s]",
           ylabel="First strict switch in CTM [s]", xlim=(0, 10.4), ylim=(0, 11.1))
    ax.legend(loc="upper left", frameon=False, labelspacing=.35)

    selections = [
        (axes["b"], green, "(b) Platoon on green", [(1, 4), (4, 4)], 14, None),
        (axes["c"], red, "(c) Platoon on red, empty green", [(0, 2), (0, 8)], 14, 5),
    ]
    for ax, data, label, counts, xmax, marker_time in selections:
        for (n_a, n_b), color, marker in zip(counts, (BLUE, ORANGE), ("o", "s")):
            series = data.query("n_cells == 40 and lam_A > 0 and n_A == @n_a and n_B == @n_b and tau <= @xmax")
            series = series.sort_values("tau")
            ax.plot(series.tau, series.delta, marker=marker, color=color, linewidth=1.2,
                    markersize=3, label=fr"$n_A={n_a},\ n_B={n_b}$")
            ax.plot(series.tau, series.delta_queue_view, "--", color=color, linewidth=1)
        ax.axhline(0, color=GREY, linewidth=.65)
        if marker_time is not None:
            ax.axvline(marker_time, color=GREY, linewidth=.75, linestyle=":")
        ax.set(title=label, xlim=(-.5, xmax + .5), ylabel=r"$\Delta$ [veh-s]")
        ax.legend(frameon=False, handlelength=1.25)
    axes["c"].set_xlabel(r"Platoon front delay $\tau$ [s]")
    save(fig, "platoon_rule")


def arrival_rule():
    states = pd.read_csv(DATA / "arrival_rule/platoon_states.csv")
    results = summary("arrival_rule")["closed_loop"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), layout="constrained")
    ax = axes[0]
    edge = 1.12 * np.max(np.abs(states[["delta", "adb_full_delta"]].to_numpy()))
    ax.fill_between([0, edge], -edge, 0, color="#eeeeee")
    ax.fill_between([-edge, 0], 0, edge, color="#eeeeee")
    for n, color, marker in ((10, ORANGE, "s"), (40, BLUE, "o")):
        q = states[states.n_cells == n]
        ax.scatter(q.delta, q.adb_full_delta, label=f"{15*n} m", s=7,
                   color=color, marker=marker, linewidth=0, alpha=.45)
    mismatch = states[states.adb_full != states.switch_full]
    ax.scatter(mismatch.delta, mismatch.adb_full_delta, label="Action differs",
               s=19, color=INK, marker="x", linewidth=.75)
    ax.axhline(0, color=GREY, linewidth=.7)
    ax.axvline(0, color=GREY, linewidth=.7)
    ax.set_xscale("symlog", linthresh=5)
    ax.set_yscale("symlog", linthresh=5)
    ax.set(xlim=(-edge, edge), ylim=(-edge, edge),
           title="(a) Matched-count states", xlabel=r"CTM planner $\Delta$ [veh-s]",
           ylabel=r"ADB $\Delta$ [veh-s]")
    ticks = [-100, -10, 0, 10, 100]
    ax.set_xticks(ticks, labels=["−100", "−10", "0", "10", "100"])
    ax.set_yticks(ticks, labels=["−100", "−10", "0", "10", "100"])
    ax.legend(frameon=False, loc="lower right", markerscale=1.3)

    ax = axes[1]
    lengths = ("10", "20", "40")
    x = np.arange(len(lengths))
    for view, color, marker in (("full", BLUE, "o"), ("stopped", ORANGE, "s")):
        for policy, style, fill, offset in (("MPC", "-", color, -.05), ("ADB", "--", "white", .05)):
            delays = [results[n]["mean_signal_delay_s_per_vehicle"][f"{policy}-{view}"] for n in lengths]
            ax.plot(x + offset, delays, color=color, linestyle=style, marker=marker,
                    markerfacecolor=fill, label=f"{policy}, {view}", linewidth=1.15,
                    markersize=4.5)
    ax.set(title="(b) Signal delay in closed loop", xticks=x,
           xticklabels=[f"{15*int(n)} m" for n in lengths], xlabel="Road length",
           ylabel="Signal delay [s per arrival]")
    ax.legend(frameon=False, ncol=2, loc="lower left", handlelength=1.35)
    save(fig, "arrival_rule")


def regime_map():
    table = pd.read_csv(DATA / "regime/summary.csv")
    raw = pd.read_csv(DATA / "regime/episodes.csv")
    keys = ["n_cells", "burst", "level", "all_red"]
    # Convert the original paired-bootstrap cost interval to seconds per arrival
    # using the stored matched denominator, before rounding report values.
    intervals = []
    for key, group in raw.groupby(keys):
        cost = group.pivot(index="seed", columns="policy", values="total_vehicle_seconds")
        arrivals = group.loc[group.policy == "Unsignalized", "arrival_vehicles"].mean()
        gap = (cost["MPC-stopped"] - cost["MPC-full"]).to_numpy()
        rng = np.random.default_rng(513)
        estimates = gap[rng.integers(0, len(gap), (10_000, len(gap)))].mean(axis=1)
        low, high = np.quantile(estimates, [0.025, .975])
        intervals.append(dict(zip(keys, key), lo_s=low / arrivals, hi_s=high / arrivals))
    table = table.merge(pd.DataFrame(intervals), on=keys, validate="one_to_one")
    series = [(0., BLUE, "o", "Poisson"), (.5, TEAL, "^", "Half platooned"),
              (1., ORANGE, "s", "Fully platooned")]
    metrics = [
        ("pos_value_mpc_s_per_vehicle", "lo_s", "hi_s", "pos_value_adb_s_per_vehicle", "Saving [s per arrival]"),
        ("pos_value_mpc_delay_pct", "pos_value_mpc_delay_ci_lo_pct", "pos_value_mpc_delay_ci_hi_pct",
         "pos_value_adb_delay_pct", "Share of stopped delay"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.45), sharey="row", layout="constrained")
    for row, (y, lo, hi, adb, ylabel) in enumerate(metrics):
        axes[row, 0].set_ylabel(ylabel)
        if row == 1:
            axes[row, 0].yaxis.set_major_formatter(PercentFormatter(decimals=0))
        for col, n in enumerate((10, 40)):
            ax = axes[row, col]
            for burst, color, marker, _ in series:
                group = table.query("n_cells == @n and all_red == 2 and burst == @burst").sort_values("level")
                x = group.level + (burst - .5) * .005
                ax.errorbar(x, group[y], yerr=[group[y] - group[lo], group[hi] - group[y]],
                            color=color, marker=marker, linewidth=1, markersize=3.5, capsize=1.5)
                ax.scatter(x + .003, group[adb], marker=marker, s=13, facecolor="white",
                           edgecolor=color, linewidth=.85, zorder=3)
            ax.set(xticks=[.08, .16, .24])
            if row == 0:
                ax.set_title(f"{15*n} m, clearance 5 s")
            else:
                ax.set_xlabel("Demand [veh/s/approach]")
        ax = axes[row, 2]
        for burst, color, _, _ in (series[0], series[2]):
            for n, marker, style, offset in ((10, "s", "--", -.11), (40, "o", "-", .11)):
                group = table.query("n_cells == @n and level == .16 and burst == @burst").sort_values("lost_time_s")
                ax.errorbar(group.lost_time_s + offset, group[y],
                            yerr=[group[y] - group[lo], group[hi] - group[y]], color=color,
                            linestyle=style, marker=marker, markersize=3.5, capsize=1.5, linewidth=1)
        ax.set(xticks=[4, 5, 7, 10])
        if row == 0:
            ax.set_title("Demand 0.16 per approach")
        else:
            ax.set_xlabel("Clearance [s]")
        for ax in axes[row]:
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#dddddd", linewidth=.5)
            ax.set_axisbelow(True)
    arrival_legend = [Line2D([], [], color=color, marker=mark, label=label, markersize=4)
                      for _, color, mark, label in series]
    view_legend = [
        Line2D([], [], color=INK, marker="o", linestyle="none", label="MPC", markersize=4),
        Line2D([], [], color=INK, marker="o", linestyle="none", markerfacecolor="white",
               label="ADB", markersize=4),
        Line2D([], [], color=INK, marker="s", linestyle="--", label="150 m", markersize=4),
        Line2D([], [], color=INK, marker="o", linestyle="-", label="600 m", markersize=4),
    ]
    axes[0, 0].legend(handles=arrival_legend, frameon=False, loc="upper left", handlelength=1.2)
    axes[0, 1].legend(handles=view_legend[:2], frameon=False, loc="upper left", handlelength=1.2)
    axes[0, 2].legend(handles=view_legend[2:], frameon=False, loc="upper left", handlelength=1.2)
    save(fig, "regime_map")


def planner_imitation():
    data = summary("distill")
    seed = summary("seed_study")
    dagger = pd.read_csv(DATA / "distill/dagger.csv")
    refs = data["references"]
    rows = [
        ("Tuned pressure", [refs["Max-pressure"]], GREY, "s"),
        ("Committed DQN", [refs["Double-DQN"]], GREY, "o"),
        ("DQN, rates zeroed", [d["mean"] for d in seed["variants"]["no_rate_obs"]["per_seed"].values()], GREY, "o"),
        ("Student, stopped", list(data["students"]["counts"]["per_init_seed"].values()), ORANGE, "D"),
        ("Planner, stopped", [refs["MPC-stopped"]], ORANGE, "s"),
        ("Student, full", list(data["students"]["full"]["per_init_seed"].values()), BLUE, "D"),
        ("Teacher, full", [refs["MPC-full"]], BLUE, "s"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), layout="constrained",
                             gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    for i, (_, values, color, marker) in enumerate(rows):
        offset = np.linspace(-.17, .17, len(values)) if len(values) > 1 else [0]
        ax.scatter(values, i + np.asarray(offset), color=color, marker=marker, s=16)
        if len(values) > 1:
            ax.vlines(np.mean(values), i - .28, i + .28, color=color, linewidth=1.35)
    ax.set(title="(a) Held-out cost", xlabel="Vehicle-time [veh-s per case]",
           yticks=range(len(rows)), yticklabels=[r[0] for r in rows], ylim=(6.5, -.5))

    ax = axes[1]
    for view, color, marker, label in (("full", BLUE, "o", "Full"), ("counts", ORANGE, "s", "Stopped")):
        rate = (dagger[dagger.student == view].groupby("iteration").on_policy_agreement
                .agg(["mean", "min", "max"]))
        ax.fill_between(rate.index, rate["min"], rate["max"], color=color, alpha=.19)
        ax.plot(rate.index, rate["mean"], marker=marker, color=color, label=label,
                linewidth=1.2, markersize=3.5)
    bottom = np.floor(dagger.on_policy_agreement.min() * 20) / 20
    ax.set(title="(b) Student action agreement", xlabel="DAgger round, before refit",
           ylabel="Agreement with teacher", xticks=range(1, 6), ylim=(bottom, 1.005))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.legend(frameon=False, loc="center left")
    save(fig, "planner_imitation")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    seed_study()
    reduced_bellman()
    platoon_rule()
    arrival_rule()
    regime_map()
    planner_imitation()
