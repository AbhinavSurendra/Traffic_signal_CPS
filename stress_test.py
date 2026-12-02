#!/usr/bin/env python3
"""Infeasible-demand counterexample: legal signals cannot prevent indefinite queues.

Writes to outputs/stress/stress_results.csv by default. The reference snapshot in
outputs/final/ is regenerated only when that path is passed explicitly with --output.
"""
import argparse
from pathlib import Path
import pandas as pd
from traffic_cps.core import TrafficConfig
from traffic_cps.evaluation import rollout
from traffic_cps.policies import FixedTime,MaxPressure


def run():
    cfg=TrafficConfig(stochastic_arrivals=False,horizon=300)
    rows=[]
    for demand in ([.22,.22],[.45,.45]):
        for name,policy in [('Fixed-time',FixedTime(24)),('Max-pressure',MaxPressure(8))]:
            r,_=rollout(policy,cfg,seed=123,profile='constant',demand=demand)
            rows.append({'demand_A':demand[0],'demand_B':demand[1],'policy':name,
                         'max_external_queue':r['max_external_queue'],
                         'boundary_queue_sat':r['boundary_queue_sat'],
                         'min_robustness_vehicles':r['boundary_queue_robustness_vehicles'],
                         'mean_occupancy':r['mean_vehicles_in_system']})
    return pd.DataFrame(rows)


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='outputs/stress/stress_results.csv')
    a=p.parse_args(argv)
    df=run()
    out=Path(a.output)
    out.parent.mkdir(exist_ok=True,parents=True)
    df.to_csv(out,index=False)
    print(df.to_string(index=False))
    return out


if __name__=='__main__': main()
