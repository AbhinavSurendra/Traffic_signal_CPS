"""Summarize the fixed 2x2 study and render its paired numerical comparisons."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEEDS = (513, 514, 515)
FACTORS = ("local_local", "both_local", "local_global", "both_global")
CONTRASTS = {
    "observation_at_local": (-1, 1, 0, 0),
    "observation_at_global": (0, 0, -1, 1),
    "objective_at_local": (-1, 0, 1, 0),
    "objective_at_augmented": (0, -1, 0, 1),
    "observation_main": (-.5, .5, -.5, .5),
    "objective_main": (-.5, -.5, .5, .5),
    "interaction": (1, -1, -1, 1),
    "combined_vs_control": (-1, 0, 0, 1),
}
METRICS = ("network_cost", "local_cost", "exits", "residual", "blocked", "clearance")
EPS = 1e-8


def paired_intervals(difference, rates, rng):
    values = difference.unstack(["rate", "case"])
    for rate in ("all", *rates):
        strata = rates if rate == "all" else [rate]
        array = np.stack([values.loc[list(SEEDS), r].to_numpy() for r in strata], axis=1)
        # Resample matched streams within demand strata and matched training seeds.
        seed_draw = rng.integers(len(SEEDS), size=(4000, len(SEEDS)))
        boot = np.zeros(4000)
        for stratum in range(array.shape[1]):
            stream_draw = rng.integers(12, size=(4000, 12))
            boot += array[seed_draw[:, :, None], stratum, stream_draw[:, None, :]].mean(axis=(1, 2))
        boot /= array.shape[1]
        yield dict(rate=rate, mean=array.mean(), lo=np.quantile(boot, .025), hi=np.quantile(boot, .975),
                   **{f"seed_{seed}": avg for seed, avg in zip(SEEDS, array.mean(axis=(1, 2)))})


def paired_tables(rows):
    variants = rows.query("training_seed >= 0")
    baselines = rows.query("training_seed == -1")
    rates = sorted(rows.rate.unique())
    rng = np.random.default_rng(140013)
    contrasts, comparisons = [], []
    for metric in METRICS:
        grid = variants.pivot(index=["training_seed", "rate", "case"], columns="policy", values=metric)
        matrix = grid.loc[:, FACTORS]
        for effect, coefficients in CONTRASTS.items():
            contrasts.extend(dict(metric=metric, effect=effect, **item) for item in
                             paired_intervals(matrix @ np.asarray(coefficients), rates, rng))
        if metric in ("network_cost", "local_cost"):
            for baseline, reference in baselines.groupby("policy"):
                ordered = reference.set_index(["rate", "case"])[metric].reindex(matrix.index.droplevel("training_seed"))
                for policy in FACTORS:
                    comparisons.extend(dict(metric=metric, policy=policy, baseline=baseline, **item) for item in
                                       paired_intervals(matrix[policy] - ordered.to_numpy(), rates, rng))
    by_seed = rows.groupby(["policy", "training_seed", "rate"])[list(METRICS)].mean().reset_index()
    return by_seed, pd.DataFrame(contrasts), pd.DataFrame(comparisons)


def summarize_mechanisms(responses, states):
    table = responses.copy()
    table["strict"] = table.network_gap.abs() > EPS
    table["switch_agree"] = (table.network_gap < -EPS) & (table.action == 1)
    table["keep_agree"] = (table.network_gap > EPS) & (table.action == 0)
    table["ties"] = ~table.strict
    table["local_error"] = ((table.local_opt_gap > EPS) & (table.action == 1)
                            | (table.local_opt_gap < -EPS) & (table.action == 0))
    summary = table.groupby(["policy", "seed", "panel"]).agg(
        cases=("case", "size"), switches=("action", "sum"), ties=("ties", "sum"),
        strict_errors=("strict_error", "sum"), keeps_correct=("keep_agree", "sum"),
        switches_correct=("switch_agree", "sum"), mean_regret=("regret", "mean"),
        local_strict_errors=("local_error", "sum")).reset_index()
    pair_rows = []
    controlled = table[~table.panel.str.startswith("visited")]
    for (policy, seed, panel, group), group_rows in controlled.groupby(
            ["policy", "seed", "panel", "group"]):
        keep = group_rows.loc[group_rows.network_gap > EPS]
        switch = group_rows.loc[group_rows.network_gap < -EPS]
        directions = switch.reward_gap.to_numpy()[:, None] - keep.reward_gap.to_numpy()[None, :]
        gaps = group_rows.network_gap.to_numpy()
        scores = group_rows.reward_gap.to_numpy()
        lower_network_gap = gaps[:, None] < gaps[None, :] - EPS
        higher_switch_score = scores[:, None] > scores[None, :] + EPS
        pair_rows.append(dict(policy=policy, seed=seed, panel=panel, group=group,
                              reversals=len(keep)*len(switch), score_correct_direction=int((directions > EPS).sum()),
                              both_actions_correct=int((keep.action == 0).sum() * (switch.action == 1).sum()),
                              unequal_gap_pairs=int(lower_network_gap.sum()),
                              ordered_gap_pairs=int((lower_network_gap & higher_switch_score).sum()),
                              action_changes=np.unique(group_rows.action).size - 1,
                              reward_gap_span=np.ptp(group_rows.reward_gap),
                              input_variants=group_rows.input_sha256.nunique()))
    free = states.dropna(subset=["continuous_gap"])
    theory = []
    for panel, group in free.groupby("panel"):
        for predictor, comparator in (("queue_gap", "network_gap"), ("continuous_gap", "paired_ctm_gap"),
                                      ("continuous_gap", "network_gap")):
            x, y = group[predictor].to_numpy(), group[comparator].to_numpy()
            sx, sy = np.sign(np.where(abs(x) > EPS, x, 0)), np.sign(np.where(abs(y) > EPS, y, 0))
            theory.append(dict(panel=panel, predictor=predictor, comparator=comparator, cases=len(x),
                               strict_opposite=int((sx*sy < 0).sum()), tie_mismatches=int(((sx == 0) != (sy == 0)).sum()),
                               mae=np.mean(abs(x-y)), maximum=np.max(abs(x-y))))
    return summary, pd.DataFrame(pair_rows), pd.DataFrame(theory)


def render(contrasts, pairs, out):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    costs = contrasts.query("metric == 'network_cost' and rate == 'all'").set_index("effect")
    effects = ["observation_at_local", "observation_at_global", "objective_at_local",
               "objective_at_augmented", "interaction"]
    name = ["Observation | local reward", "Observation | network reward", "Reward | local input",
            "Reward | augmented input", "Interaction"]
    colors = ("#007b91", "#d2723c", "#3d4b7d")
    ax = axes[0]
    ax.axvline(0, color=".65", lw=1)
    for j, effect in enumerate(effects):
        row = costs.loc[effect]
        ax.plot([row.lo, row.hi], [j, j], color=".25", lw=1.2)
        for i, seed in enumerate(SEEDS):
            ax.scatter(row[f"seed_{seed}"], j + (.16 * (i - 1)), c=colors[i], s=17,
                       label=f"Seed {seed}" if j == 0 else None, zorder=3)
        ax.scatter(row["mean"], j, marker="D", facecolor="white", edgecolor=".2", s=21, zorder=4)
    ax.set(yticks=range(len(name)), yticklabels=name, xlabel="Paired network cost change [veh·s]",
           title="Held-out closed-loop episodes")
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="best", fontsize=7)
    ax = axes[1]
    groups = pairs.query("policy in ['both_local','both_global'] and panel in ['phase','supply','new_phase']")
    totals = groups.groupby(["policy", "seed", "panel"])[
        ["reversals", "score_correct_direction", "both_actions_correct"]].sum()
    panel_names = [("phase", "Timing\narchive"), ("new_phase", "Timing\nindependent"),
                   ("supply", "Supply\narchive")]
    for i, (panel, _) in enumerate(panel_names):
        for j, (policy, label) in enumerate((("both_local", "Local reward"), ("both_global", "Network reward"))):
            group = totals.loc[(policy, slice(None), panel), :]
            x = i + (j - .5) * .31
            direction = 100 * group.score_correct_direction / group.reversals
            actions = 100 * group.both_actions_correct / group.reversals
            ax.scatter(x + np.array([-.07, 0., .07]), direction, color=colors[j],
                       label=label if i == 0 else None, s=20, zorder=3)
            ax.scatter(x + np.array([-.07, 0., .07]), actions, edgecolor=colors[j],
                       marker="s", facecolor="none", s=22, zorder=4)
    ax.set(xticks=range(len(panel_names)), xticklabels=[label for _, label in panel_names],
           ylabel="Strict CTM reversal pairs [%]", ylim=(-5, 110),
           title="Matched physical counterfactuals\n● Correct score shift   □ Both actions correct")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.savefig(out / "factorial_comparison.pdf")
    plt.close(fig)


def render_departures(series, continuations, out):
    case = "phase_2_11"
    rows = continuations.query("case == @case")
    # Seed 513 illustrates failure. Seed 515 is the recovered partial-service
    # case. The paired panels and tables retain all three seeds.
    selected = rows.query("(seed == 513 and policy in ['both_global','local_local']) or "
                          "(seed == 515 and policy == 'both_global') or "
                          "policy in ['optimal_ctm','two_plan_ctm']")
    selected = selected[selected["first"] == selected.greedy_first]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), layout="constrained", sharex=True)
    labels = {"optimal_ctm": "Optimized CTM", "two_plan_ctm": "Two-plan CTM",
              "local_local": "Local input / local reward (513)",
              "both_global": "Augmented input / network reward"}
    styles = {"optimal_ctm": ("#141414", "-"), "two_plan_ctm": ("#8a8a8a", "--"),
              "local_local": ("#d2723c", ":"), "both_global": ("#007b91", "-.")}
    for row in selected.itertuples():
        path = series.query("case == @case and policy == @row.policy and seed == @row.seed and first == @row.first")
        color, style = styles[row.policy]
        label = labels[row.policy]
        if row.policy == "both_global":
            label += f" ({row.seed})"
            style = (0, (1.5, 2)) if row.seed == 515 else style
        zorder = 4 if row.policy == "both_global" and row.seed == 515 else 2
        for ax, column in zip(axes, ("exited_a2", "exited_b1")):
            ax.step(np.arange(len(path) + 1), np.r_[0., path[column].cumsum()], where="post",
                    color=color, ls=style, label=label, lw=1.6, zorder=zorder)
    axes[0].set(title="Mainline exits at J2", ylabel="Cumulative departures [vehicles]")
    axes[1].set(title="Side-road exits at J1")
    axes[0].axvline(13, color=".68", lw=.8)
    axes[0].text(13.4, .10, "J2 closes", color=".3", fontsize=8)
    for ax in axes:
        ax.set(xlabel="Time after decision [s]", xlim=(0, 22))
    axes[1].legend(frameon=False, fontsize=7)
    fig.savefig(out / "partial_service_departures.pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--diagnostics", type=Path, required=True)
    args = p.parse_args()
    results, seeds = [], []
    for seed in SEEDS:
        folder = args.runs / str(seed)
        meta = json.loads((folder / "run.json").read_text())
        updates = meta["trained"]
        assert len({x["initial_weights_sha256"] for x in updates.values()}) == 1
        assert all(x["final_weights_sha256"] != x["initial_weights_sha256"] for x in updates.values())
        training = [pd.read_csv(folder / f"{name}_training.csv") for name in FACTORS]
        for name, rows in zip(FACTORS, training):
            assert len(rows) == 180 and rows.updates.iloc[-1] == 13326
            cost = rows["local_cost" if name.endswith("_local") else "network_cost"]
            np.testing.assert_allclose(rows.reward, -cost / 50., rtol=0, atol=1e-9)
            assert rows[["episode", "rate", "offset", "arrival_sha256"]].equals(
                training[0][["episode", "rate", "offset", "arrival_sha256"]])
        table = pd.read_csv(folder / "evaluation.csv")
        seeds.append(table.query("training_seed == -1"))
        results.append(table.query("training_seed >= 0"))
    assert all(table.equals(seeds[0]) for table in seeds)
    rows = pd.concat([*results, seeds[0]], ignore_index=True)
    assert len(rows) == 648
    assert (rows.groupby("case")[["offset", "arrival_sha256", "rate"]].nunique() == 1).all().all()
    assert rows.max_mass_error.max() < 1e-9
    by_seed, effects, comparisons = paired_tables(rows)
    out = args.diagnostics
    metrics, pairs, theory = summarize_mechanisms(pd.read_csv(out / "responses.csv"), pd.read_csv(out / "states.csv"))
    for name, data in (("heldout", rows), ("heldout_by_seed", by_seed), ("factorial_contrasts", effects),
                       ("paired_baseline_comparisons", comparisons),
                       ("mechanism_metrics", metrics), ("mechanism_pairs", pairs), ("theory_comparison", theory)):
        data.to_csv(out / f"{name}.csv", index=False)
    render(effects, pairs, out)
    render_departures(pd.read_csv(out / "trajectories.csv"), pd.read_csv(out / "continuations.csv"), out)


if __name__ == "__main__":
    main()
