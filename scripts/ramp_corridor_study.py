"""Street-freeway coupling: the two-signal corridor feeding a metered on-ramp.

Three parts, all with the coordinated fixed-time baseline of INVESTIGATION.md section 12
(24 s green at both junctions, J2 advanced 48 s), so the signal plan is state-independent:

A. Deterministic benchmark: constant heavy demand, open sink vs a tight meter with and without
   queue override. Traces the spillback chain ramp full -> J2 blocked -> A2 spill -> J1 blocked.
B. Paired sweep on the section-12 test streams (seeds 6101-6112, same generator), moderate and
   heavy regimes, meter rates 0.10/0.15/0.20 veh/s, with and without override at 80% storage.
C. Certificate: for each meter rate, the largest symmetric mean demand (+/-10%, merge capacity
   0.45-0.5 veh/s) for which the ramp provably never limits J2's mainline discharge.

The freeway side is not modelled here: metering has no benefit in this script, only its cost to
the street and the burstiness it removes from freeway inflow. ramp_metering/ models the benefit.

    python scripts/ramp_corridor_study.py [--output outputs/investigation/ramp_corridor]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from traffic_cps.network import A2  # noqa: E402
from traffic_cps.policies import FixedTime  # noqa: E402
from traffic_cps.ramp_corridor import RampConfig, RampCorridor, certify_fixed_time  # noqa: E402

REGIMES = {"light": .08, "moderate": .16, "heavy": .23}      # same order as scripts/network_transfer.py
TEST = tuple(range(6101, 6113))
HORIZON, OFFSET, GREEN, STORAGE = 600, 48, 24, 20.0
FIXED = FixedTime(GREEN)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
INK2, REF = "#666666", "#666666"


def generated(regime, seed):
    """Identical to scripts/network_transfer.py::generated, so streams pair with section 12."""
    rng = np.random.default_rng([seed, list(REGIMES).index(regime), 20261206])
    return rng.poisson(REGIMES[regime], size=(HORIZON, 3)).astype(float)


def run(stream, ramp):
    net = RampCorridor(rates=tuple(stream.mean(axis=0)), ramp=ramp, offset=OFFSET)
    rows, dens = [], []
    for arrivals in stream:
        dens.append(net.density[A2].copy())
        info = net.step([FIXED.act(net.view(j)) for j in (0, 1)], arrivals)
        rows.append(dict(ramp_queue=info["ramp_queue"], ramp_in=info["ramp_in"], release=info["release"],
                         blocked_j1=info["blocked"], blocked_j2=info["blocked_j2"],
                         a2_supply=info["receiving"], override=info["override"], mass=info["mass"],
                         ramp_supply=info["ramp_supply"]))
    return net, pd.DataFrame(rows), np.array(dens)


def metrics(net, tr, ramp):
    mu_dt = net.cfg.saturation_rate * net.cfg.dt
    rel = tr.release.to_numpy()
    per_min = np.convolve(rel, np.ones(60), mode="valid") if len(rel) >= 60 else rel
    return dict(vehicle_time=net.cost, ramp_vehicle_time=float(tr.ramp_queue.sum() * net.cfg.dt),
                street_vehicle_time=net.cost - float(tr.ramp_queue.sum() * net.cfg.dt),
                blocked_j2_s=int(tr.blocked_j2.sum()), blocked_j1_s=int(tr.blocked_j1.sum()),
                spill_s=int((tr.a2_supply <= .05).sum()),
                ramp_full_s=int((tr.ramp_queue > ramp.storage - mu_dt + 1e-9).sum()),
                max_ramp_over_storage=float(tr.ramp_queue.max() / ramp.storage),
                override_s=int(tr.override.sum()), released=float(rel.sum()),
                peak_freeway_inflow_vpm=float(per_min.max()), residual=net.mass)


def first(mask):
    idx = np.flatnonzero(np.asarray(mask))
    return int(idx[0]) if len(idx) else None


def part_a(out):
    stream = np.full((HORIZON, 3), REGIMES["heavy"])
    configs = {"open sink": RampConfig(storage=1e9, meter_rate=1e9, merge_capacity=1e9),
               "meter 0.15 veh/s": RampConfig(storage=STORAGE, meter_rate=.15),
               "meter 0.15 + override": RampConfig(storage=STORAGE, meter_rate=.15, override_fraction=.8)}
    traces, rows = {}, []
    for name, ramp in configs.items():
        net, tr, dens = run(stream, ramp)
        traces[name] = (tr, dens)
        m = metrics(net, tr, ramp)
        rows.append(dict(config=name, **m, t_ramp_full=first(tr.ramp_queue > ramp.storage - net.cfg.saturation_rate),
                         t_first_j2_block=first(tr.blocked_j2), t_first_a2_spill=first(tr.a2_supply <= .05),
                         t_first_j1_block=first(tr.blocked_j1)))
    table = pd.DataFrame(rows)
    table.to_csv(out / "benchmark.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4))
    t = np.arange(HORIZON)
    for j, (name, (tr, _)) in enumerate(traces.items()):
        if name != "open sink":
            axes[0].plot(t, tr.ramp_queue, color=SERIES[j], lw=1.6, label=name)
        axes[2].plot(t[59:], np.convolve(tr.release, np.ones(60), mode="valid"), color=SERIES[j], lw=1.4,
                     label=name)
    axes[0].axhline(STORAGE, color=REF, lw=1, ls="--")
    axes[0].text(5, STORAGE + .6, "storage", color=INK2, fontsize=8)
    axes[0].set(title="Ramp queue", xlabel="time (s)", ylabel="vehicles", ylim=(0, STORAGE * 1.25))
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    _, dens = traces["meter 0.15 veh/s"]
    im = axes[1].imshow(dens.T, aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=0.15,
                        extent=[0, HORIZON, 0, 150], interpolation="nearest")
    axes[1].set(title="A2 density in veh/m, meter 0.15 (J2 at top)", xlabel="time (s)", ylabel="position on A2 (m)")
    cb = fig.colorbar(im, ax=axes[1], fraction=.046, pad=.02)
    cb.outline.set_visible(False)
    axes[2].set(title="Ramp release into freeway (60 s window)", xlabel="time (s)", ylabel="vehicles per minute",
                ylim=(0, 17))
    axes[2].legend(frameon=False, fontsize=8, loc="lower right")
    for ax in (axes[0], axes[2]):
        ax.grid(color="#e7e7e7", lw=.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Heavy constant demand, coordinated fixed time: a full ramp backs up through A2",
                 x=.01, ha="left", fontsize=10)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(out / "benchmark.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return table


def part_b(out):
    configs = {"open": RampConfig(storage=1e9, meter_rate=1e9, merge_capacity=1e9)}
    for u in (.10, .15, .20):
        configs[f"u={u:.2f}"] = RampConfig(storage=STORAGE, meter_rate=u)
        configs[f"u={u:.2f}+override"] = RampConfig(storage=STORAGE, meter_rate=u, override_fraction=.8)
    rows = []
    for regime in ("moderate", "heavy"):
        for seed in TEST:
            stream = generated(regime, seed)
            for name, ramp in configs.items():
                net, tr, _ = run(stream, ramp)
                rows.append(dict(regime=regime, seed=seed, config=name, **metrics(net, tr, ramp)))
    ep = pd.DataFrame(rows)
    ep.to_csv(out / "episodes.csv", index=False)
    base = ep[ep.config == "open"].set_index(["regime", "seed"])
    rng = np.random.default_rng(20261207)
    paired = []
    for (regime, name), g in ep[ep.config != "open"].groupby(["regime", "config"]):
        g = g.set_index(["regime", "seed"])
        for metric in ("vehicle_time", "street_vehicle_time"):
            d = (g[metric] - base[metric].loc[g.index]).to_numpy()
            boot = d[rng.integers(len(d), size=(4000, len(d)))].mean(axis=1)
            paired.append(dict(regime=regime, config=name, metric=metric, mean=d.mean(),
                               lo=np.quantile(boot, .025), hi=np.quantile(boot, .975)))
    paired = pd.DataFrame(paired)
    paired.to_csv(out / "paired.csv", index=False)

    heavy = ep[ep.regime == "heavy"].groupby("config").mean(numeric_only=True)
    us = [.10, .15, .20]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    for j, (suffix, label) in enumerate((("", "fixed meter"), ("+override", "meter + queue override"))):
        names = [f"u={u:.2f}{suffix}" for u in us]
        extra = (heavy.loc[names, "street_vehicle_time"] - heavy.loc["open", "street_vehicle_time"]) / 3600
        axes[0].plot(us, extra, color=SERIES[j], marker="o", lw=1.8, label=label)
        axes[1].plot(us, heavy.loc[names, "peak_freeway_inflow_vpm"], color=SERIES[j], marker="o", lw=1.8, label=label)
    axes[1].axhline(heavy.loc["open", "peak_freeway_inflow_vpm"], color=REF, lw=1, ls="--")
    axes[1].text(.101, heavy.loc["open", "peak_freeway_inflow_vpm"] - 1.1, "no meter", color=INK2, fontsize=8)
    axes[0].set(title="Extra street delay vs an open sink", xlabel="meter rate u (veh/s)", ylabel="vehicle-hours per episode")
    axes[1].set(title="Peak freeway inflow from the ramp", xlabel="meter rate u (veh/s)", ylabel="vehicles per minute",
                ylim=(0, None))
    axes[0].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(color="#e7e7e7", lw=.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("Heavy demand, 12 paired streams: override protects the street by giving up metering",
                 x=.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "tradeoff.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return ep, paired


def part_c(out, eps=.10):
    us = np.round(np.arange(.05, .4001, .025), 3)
    lams = np.round(np.arange(.02, .40, .0025), 4)
    rows = []
    for H in (600, 1800):
        for u in us:
            ramp = RampConfig(storage=STORAGE, meter_rate=float(u))
            ok = lambda lam: certify_fixed_time(np.full(3, lam * (1 - eps)), np.full(3, lam * (1 + eps)),  # noqa: E731
                                                ramp=ramp, horizon=H, merge_lo=.45, merge_hi=.5).robustness >= 0
            lo_i, hi_i = -1, len(lams)            # invariant: lams[lo_i] certified, lams[hi_i] not
            while hi_i - lo_i > 1:
                mid = (lo_i + hi_i) // 2
                lo_i, hi_i = (mid, hi_i) if ok(lams[mid]) else (lo_i, mid)
            rows.append(dict(horizon_s=H, meter_rate=float(u), eps=eps,
                             max_certified_demand=float(lams[lo_i]) if lo_i >= 0 else np.nan,
                             grid_capped=hi_i == len(lams)))
    cert = pd.DataFrame(rows)
    cert.to_csv(out / "certificate.csv", index=False)

    cfg = RampCorridor().cfg
    service = cfg.saturation_rate * GREEN / (2 * (GREEN + cfg.yellow + cfg.all_red))
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    ax.axvspan(service, us[-1] + .05, color="#f1efe8", lw=0)
    ax.text(service + .005, .015, f"u above J2 mainline service\n(about {service:.3f} veh/s): any\ndemand is certified",
            color=INK2, fontsize=8, va="bottom")
    for j, H in enumerate((600, 1800)):
        sub = cert[(cert.horizon_s == H) & ~cert.grid_capped]
        ax.plot(sub.meter_rate, sub.max_certified_demand, color=SERIES[j], lw=1.8, marker="o", ms=3,
                label=f"{H // 60} min horizon")
    below = us[us <= service]
    ax.plot(below, below / (1 + eps), color=REF, lw=1, ls="--", label="long-run bound u/(1+ε)")
    for name, lam in REGIMES.items():
        ax.axhline(lam, color="#c2c2c2", lw=.8, ls=":")
        ax.text(us[-1] + .004, lam, name, color=INK2, va="center", fontsize=8)
    ax.set(xlabel="meter rate u (veh/s)", ylabel="certified mean demand per source (veh/s)",
           xlim=(us[0], us[-1] + .05), ylim=(0, .3))
    ax.set_title("Demand for which the ramp provably never blocks J2 (±10%)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(color="#e7e7e7", lw=.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "certificate.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return cert


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(ROOT / "outputs/investigation/ramp_corridor"))
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    bench = part_a(out)
    ep, paired = part_b(out)
    cert = part_c(out)
    (out / "run.json").write_text(json.dumps(dict(
        horizon_s=HORIZON, offset_s=OFFSET, green_s=GREEN, storage_veh=STORAGE, merge_capacity_vps=.5,
        regimes=REGIMES, test_seeds=list(TEST), stream_recipe="default_rng([seed, regime_index, 20261206])",
        override_fraction=.8, certificate_eps=.10, certificate_merge=[.45, .5]), indent=2))
    means = ep.groupby(["regime", "config"])[["vehicle_time", "street_vehicle_time", "blocked_j2_s",
                                             "blocked_j1_s", "spill_s", "max_ramp_over_storage",
                                             "override_s", "peak_freeway_inflow_vpm"]].mean().round(2)
    means.to_csv(out / "means.csv")
    print(bench.to_string(index=False))
    print(means.to_string())
    print(paired.round(1).to_string(index=False))
    print(cert.to_string(index=False))
    print(f"J2 mainline service under the fixed plan: {RampCorridor().cfg.saturation_rate * GREEN / (2 * (GREEN + RampCorridor().cfg.yellow + RampCorridor().cfg.all_red)):.4f} veh/s")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
