"""Replay many real 30-minute windows (Zurich intersection) under the real signal plan and our policies.

    python scripts/real_data_benchmark.py            # downloads the public dataset on first use (19 MB, hash-checked)

Windows are fixed in advance: every usable weekday at 07:00, 12:00 and 17:00. Scale 1 is the logged demand;
scale 2 is a hypothetical heavier-traffic stress test (the logged plan is then a fixed schedule, not what the
actuated controller would have done). Output: outputs/real_data/{benchmark.csv, summary.json}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "dashboard"), str(ROOT)]
import real_data as rd  # noqa: E402
import replay as rp  # noqa: E402
from sim_view import POLICY_NAMES  # noqa: E402

DURATION, SCALES, HOURS = 1800, (1.0, 2.0), (7, 12, 17)
REAL = "Real signal plan"


def main():
    out = ROOT / "outputs" / "real_data"
    out.mkdir(parents=True, exist_ok=True)
    data = rd.RealData()
    starts = data.valid_starts(DURATION, HOURS)
    print(f"{len(starts)} usable windows")
    rows = []
    for i, s in enumerate(starts):
        for sc in SCALES:
            for pol in [None] + POLICY_NAMES:
                rows.append(rp.run_window(data, s, DURATION, sc, pol))
        if i % 10 == 0:
            print(i, s, flush=True)
    df = pd.DataFrame(rows)
    df["time_in_system_s"] = df.veh_s / df.arrived.clip(lower=1)
    df["day"] = df.start.str[:10]
    df.to_csv(out / "benchmark.csv", index=False)

    rng = np.random.default_rng(0)
    summary = dict(dataset=rd.CITATION, windows=len(starts), duration_s=DURATION, hours=list(HOURS),
                   note="Bootstrap resamples days (windows within a day are correlated); difference = policy minus "
                        "reference in mean time in system per arriving vehicle (s); negative = policy better.",
                   results={})
    for sc in SCALES:
        d = df[df.scale == sc]
        daily = d.groupby(["day", "policy"]).time_in_system_s.mean().unstack()
        green = d.groupby("policy").green_share.mean().to_dict()
        res = {"mean_time_in_system_s": daily.mean().round(2).to_dict(), "mean_green_share": {k: round(v, 3) for k, v in green.items()}}
        for ref in (REAL, POLICY_NAMES[2]):          # real plan, and fixed-time (similar green availability)
            for pol in POLICY_NAMES:
                if pol == ref:
                    continue
                diff = (daily[pol] - daily[ref]).dropna().to_numpy()
                boots = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
                res[f"{pol} vs {ref}"] = dict(mean_diff_s=round(float(diff.mean()), 2),
                                               ci95=[round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
                                               days_policy_better=int((diff < 0).sum()), days=len(diff))
        summary["results"][f"scale_{sc:g}"] = res
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["results"], indent=1)[:3000])


if __name__ == "__main__":
    main()
