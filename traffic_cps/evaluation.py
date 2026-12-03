"""Independent evaluation on the *actual* CTM trace (never predicted states)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .core import CTMIntersection, Phase, TrafficConfig
from .policies import FixedTime, MaxPressure


def monitor(trace, cfg: TrafficConfig, service_window=50, min_congestion=2.0):
    """Finite-trace STL-style Boolean + robustness summaries.

    Capacity: G (Q_source_limit - Q_source >= 0), quantitative robustness
    is the minimum margin. Service: G_[0,T-W] (congested_i > 2 ->
    F_[0,W] (green_i)). Window quantifies time to receive a green interval,
    NOT guarantee of a completed discharge. Signal controller has automatic
    max green so bound should hold for sufficiently long traces.
    """
    if not trace:
        raise ValueError("Empty trace")
    # Signal non-conflict property is structurally enforced by integer phase.
    greens=np.asarray([r['green'] for r in trace],dtype=int)
    queues=np.asarray([r['source_queue'] for r in trace],dtype=float)
    congested=np.asarray([r['congested_count'] for r in trace],dtype=float)
    mass=np.asarray([abs(r['mass_error']) for r in trace],dtype=float)
    margin=cfg.boundary_queue_limit - queues
    nlook=int(round(service_window/cfg.dt))
    service_violations=0
    antecedents=0
    for i in range(len(trace)-nlook):
        for approach in range(2):
            if congested[i,approach] > min_congestion:
                antecedents+=1
                if not np.any(greens[i:i+nlook+1] == approach):
                    service_violations+=1
    # Independent automaton audit from logs: min/max, no mid-clearance switch.
    illegal=0
    for r in trace:
        legal=r['legal_actions_before']
        if not legal[r['action']]:
            illegal+=1
    return {
        "conflicting_green_sat": bool(np.all(np.isin(greens,[-1,0,1]))),
        "signal_action_sat": illegal == 0,
        "signal_action_violations": illegal,
        "boundary_queue_sat": bool(np.min(margin)>=-1e-9),
        "boundary_queue_robustness_vehicles": float(np.min(margin)),
        "service_window_sat": service_violations == 0,
        "service_window_violations": int(service_violations),
        "service_window_antecedents": int(antecedents),
        "max_mass_balance_residual": float(np.max(mass)),
    }


def rollout(policy, cfg: TrafficConfig, seed=0, profile='variable', demand=None, **reset_kw):
    env=CTMIntersection(cfg)
    env.reset(seed=seed,profile=profile,demand=demand,**reset_kw)
    trace=[]
    while env.t < cfg.horizon:
        a=policy.act(env)
        _,_,_,info=env.step(a)
        trace.append(info)
    mon=monitor(trace,cfg)
    arrivals=float(env.cumulative_arrivals.sum())
    departures=float(env.cumulative_departures.sum())
    record={
        "seed":seed, "profile":profile,
        "total_vehicle_seconds":env.total_vehicle_seconds,
        "mean_vehicles_in_system":env.total_vehicle_seconds/(cfg.horizon*cfg.dt),
        "throughput_vehicles":departures,
        "arrival_vehicles":arrivals,
        "end_vehicles":env.total_vehicle_count,
        "mean_travel_time_lower_bound_s": env.total_vehicle_seconds/max(1,arrivals),
        "max_external_queue":float(max(np.max(r['source_queue']) for r in trace)),
        "max_congested":float(max(np.max(r['congested_count']) for r in trace)),
        "switches":int(sum(r['phase_before'] in (0,3) and r['action']==1 for r in trace)),
    }
    record.update(mon)
    return record, trace


def unsignalized_reference(cfg: TrafficConfig, seed=0, profile='variable', demand=None, **reset_kw):
    """Vehicle-seconds of the same arrival stream with no signal conflict (Dec 2026).

    Each approach is simulated with its own green held throughout (the clock is reset
    every step, so neither g_max nor clearance applies); the arrival draws do not depend
    on the signal, so both runs see the identical stream that ``rollout`` sees. A
    policy's total vehicle-seconds minus this reference is the delay caused by the
    signal (sharing the stop line, clearance losses and timing), free-flow travel and
    entry queueing excluded.
    """
    total = 0.
    for a in (0, 1):
        env = CTMIntersection(cfg)
        env.reset(seed=seed, profile=profile, demand=demand, **reset_kw)
        if a == 1:
            env.signal.phase = Phase.B_GREEN
        while env.t < cfg.horizon:
            env.signal.elapsed = 0
            total += (env.density[a].sum() * cfg.dx + env.source_queue[a]) * cfg.dt
            env.step(0)
    return total


def evaluate_policies(policies, cfg, seeds=(101,102,103,104,105), profiles=('variable', 'wave')):
    results=[]
    for name,pol in policies.items():
        for profile in profiles:
            for seed in seeds:
                rec,_=rollout(pol,cfg,seed=seed,profile=profile)
                rec['policy']=name
                results.append(rec)
    return pd.DataFrame(results)


def summary(df):
    rows=[]
    for name,grp in df.groupby('policy'):
        rows.append({
            'policy':name,
            'mean_vehicle_seconds':grp.total_vehicle_seconds.mean(),
            'std_vehicle_seconds':grp.total_vehicle_seconds.std(),
            'mean_occupancy':grp.mean_vehicles_in_system.mean(),
            'mean_throughput':grp.throughput_vehicles.mean(),
            'mean_end_vehicles':grp.end_vehicles.mean(),
            'mean_switches':grp.switches.mean(),
            'queue_capacity_satisfaction':grp.boundary_queue_sat.mean(),
            'bounded_service_satisfaction':grp.service_window_sat.mean(),
            'minimum_queue_robustness':grp.boundary_queue_robustness_vehicles.min(),
            'maximum_mass_error':grp.max_mass_balance_residual.max(),
        })
    return pd.DataFrame(rows).sort_values('mean_vehicle_seconds')
