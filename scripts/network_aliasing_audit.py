"""Recompute observation-aliasing lower bounds from archived controlled states."""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/"outputs/investigation"
EPS=1e-9


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def bound(rows,key,gap):
    groups=defaultdict(list)
    for r in rows:groups[key(r)].append(float(r[gap]))
    count=0;regret=0.
    for g in groups.values():
        count+=min(sum(v>EPS for v in g),sum(v<-EPS for v in g))
        regret+=min(sum(max(v,0.) for v in g),sum(max(-v,0.) for v in g))
    return dict(states=len(rows),groups=len(groups),min_strict_errors=count,
                min_mean_regret_veh_s=regret/len(rows))


def main():
    phase=read(ROOT/"network_theory/remote_verification/boundary_cases.csv")
    supply=[r for r in read(ROOT/"network_transfer/counterfactuals/counterfactuals.csv")
            if r["panel"]=="supply" and r["horizon"]=="40" and float(r["dx_m"])==15
            and r["joint"]=="False"]
    print(json.dumps(dict(phase=bound(phase,lambda r:r["tau"],"optimal_ctm_gap"),
                         supply=bound(supply,lambda r:r["features"],"network_gap")),indent=2))

if __name__=="__main__":main()
