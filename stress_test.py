#!/usr/bin/env python3
"""Infeasible-demand counterexample: legal signals cannot prevent indefinite queues."""
from pathlib import Path
import pandas as pd
from traffic_cps.core import TrafficConfig
from traffic_cps.evaluation import rollout
from traffic_cps.policies import FixedTime,MaxPressure


def main():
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
    out=Path('outputs/final/stress_results.csv')
    out.parent.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(out,index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__': main()
