#!/usr/bin/env python3
"""Train + evaluate course project: reproducible fixed-time/max-pressure/DQN tests."""
import argparse, json
from pathlib import Path
import pandas as pd
from traffic_cps.core import TrafficConfig
from traffic_cps.policies import FixedTime,MaxPressure
from traffic_cps.rl import train_dqn,load_dqn
from traffic_cps.evaluation import evaluate_policies,summary
from traffic_cps.figures import make_figures


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train-episodes',type=int,default=120)
    p.add_argument('--eval-seeds',type=int,default=8)
    p.add_argument('--horizon',type=int,default=300)
    p.add_argument('--output',default='outputs')
    p.add_argument('--seed',type=int,default=513)
    p.add_argument('--no-train',action='store_true')
    p.add_argument('--skip-bellman',action='store_true')
    a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    cfg=TrafficConfig(horizon=a.horizon)
    checkpoint=out/'dqn.pt'
    if a.no_train:
        agent=load_dqn(checkpoint,cfg)
        training=[]
    else:
        agent,training=train_dqn(cfg,episodes=a.train_episodes,seed=a.seed,outfile=str(checkpoint),episode_horizon=a.horizon)
        pd.DataFrame(training).to_csv(out/'training.csv',index=False)
    # Tune baseline settings on validation seeds disjoint from RL training
    # and from test seeds, to avoid deliberately weak reference controllers.
    fixed_candidates=[12,16,20,24,30,36]
    pressure_candidates=[0,1,2,3,5,8,12]
    candidates={**{f"Fixed-time g={v}":FixedTime(v) for v in fixed_candidates},
                **{f"Max-pressure m={v}":MaxPressure(v) for v in pressure_candidates}}
    tuning=evaluate_policies(candidates,cfg,seeds=range(1101,1107),profiles=('variable','wave'))
    tune_scores=tuning.groupby('policy')['total_vehicle_seconds'].mean().sort_values()
    tune_scores.rename('mean_vehicle_seconds').to_csv(out/'baseline_validation.csv')
    best_fixed=next(n for n in tune_scores.index if n.startswith('Fixed-time'))
    best_mp=next(n for n in tune_scores.index if n.startswith('Max-pressure'))
    print(f"Validation-selected baselines: {best_fixed}, {best_mp}")
    policies={'Fixed-time':candidates[best_fixed],
              'Max-pressure':candidates[best_mp], 'Double-DQN':agent}
    seeds=range(2101,2101+a.eval_seeds)
    df=evaluate_policies(policies,cfg,seeds=seeds,profiles=('variable','wave'))
    s=summary(df)
    df.to_csv(out/'episode_metrics.csv',index=False)
    s.to_csv(out/'policy_summary.csv',index=False)
    make_figures(df,training,str(out),cfg,agent=agent,run_bellman=not a.skip_bellman)
    (out/'experiment_config.json').write_text(json.dumps({'traffic_config':vars(cfg),'training_episodes':a.train_episodes,'eval_seeds':a.eval_seeds,'seeds':list(seeds),'training_seed':a.seed, 'baseline_validation_seeds':list(range(1101,1107)), 'selected_fixed_baseline':best_fixed,'selected_pressure_baseline':best_mp, 'note':'Held-out test seeds disjoint from training/validation, same across all policies. Validation selects baseline settings only; policy network is not trained on validation seeds.'},indent=2))
    print('\nRESULTS (lower vehicle-seconds is better):')
    print(s.to_string(index=False,float_format=lambda x:f'{x:,.3f}'))
    print(f'\nSaved all outputs in: {out.resolve()}')

if __name__=='__main__': main()
