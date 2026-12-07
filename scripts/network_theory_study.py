"""Validate continuous two-plan and reduced delay models against coupled CTM.
Run from repository root: python -m scripts.network_theory_study --output DIR
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from traffic_cps.core import TrafficConfig
from traffic_cps.planner import _patterns
from traffic_cps.network import corridor_flux
from traffic_cps.network_theory import two_plan_gap, queue_costs


def block(cfg, end, mass, density):
    edges=np.arange(cfg.n_cells+1)*cfg.dx
    return density*np.maximum(0.,np.minimum(edges[1:],end)-np.maximum(edges[:-1],end-mass/density))/cfg.dx


def ctm_costs(cfg,rho0,s1,s2):
    n,h=s1.shape
    rho=np.broadcast_to(rho0,(n,*rho0.shape)).copy()
    queues=np.zeros((n,3)); arrivals=np.zeros_like(queues)
    global_cost=np.zeros(n); local_cost=np.zeros(n); blocked=np.zeros(n,dtype=bool)
    for t in range(h):
        global_cost+=rho.sum(axis=(1,2))*cfg.dx
        local_cost+=rho[:,:2].sum(axis=(1,2))*cfg.dx
        served=np.stack((s1[:,t],s2[:,t]),axis=-1)
        f=corridor_flux(cfg,rho,queues,arrivals,served)
        send=np.minimum(np.minimum(cfg.capacity,cfg.free_speed*rho[:,0,-1]),cfg.saturation_rate)
        blocked |= (s1[:,t]==0)&(send-f[:,0,-1]>1e-9)
        rho+=(f[...,:-1]-f[...,1:])*cfg.dt/cfg.dx
    return global_cost,local_cost,blocked


def gap(cost,sw):
    return float(cost[sw].min()-cost[~sw].min())


def plans(cfg,a,b,tau,h,age=12):
    # Integer-clock analogues of the continuous complete-service plans.
    ka=int(np.ceil(tau+a/cfg.saturation_rate-1e-10))
    gb=max(cfg.green_min,int(np.ceil(b/cfg.saturation_rate-1e-10)))
    clear=cfg.yellow+cfg.all_red
    if not max(1,cfg.green_min-age) <= ka <= cfg.green_max-age or gb > cfg.green_max:
        raise ValueError("two-plan schedule not available")
    k=[0]*ka+[-1]*clear
    s=[-1]*clear+[1]*gb+[-1]*clear
    for seq,who in ((k,1),(s,0)):
        while len(seq)<h:
            seq.extend([who]*cfg.green_max+[-1]*clear)
            who=1-who
    return np.array([k[:h],s[:h]])


def run_case(a,b,tau,downstream_age,h=40,grid=1):
    cfg=TrafficConfig(stochastic_arrivals=False)
    rho=np.zeros((4,cfg.n_cells))
    rho[0]=block(cfg,150-15*tau,a,cfg.critical_density)
    rho[1]=block(cfg,150,b,cfg.jam_density)
    if not np.isclose(rho[0].sum()*cfg.dx,a):
        raise ValueError("platoon exceeds road")
    arrivals=np.zeros(h); arrivals[:cfg.n_cells]=rho[0,::-1]*cfg.dx
    s1=_patterns(12,h,8,40,5,grid)
    t=np.arange(h); phase=(t+downstream_age)%58
    s2=np.broadcast_to(np.where(phase<24,0,np.where((phase>=29)&(phase<53),1,-1)),s1.shape)
    gc,lc,blocked=ctm_costs(cfg,rho,s1,s2)
    gq,lq=queue_costs(arrivals,b,s1,s2,10,cfg.saturation_rate)
    sw=s1[:,0]<0
    p=plans(cfg,a,b,tau,h)
    p2=s2[:2]
    pc,pl,pblocked=ctm_costs(cfg,rho,p,p2)
    pq,_=queue_costs(arrivals,b,p,p2,10,cfg.saturation_rate)
    theory=two_plan_gap(a,b,tau,10,downstream_age,h,downstream_offset=downstream_age)
    return dict(a=a,b=b,tau=tau,downstream_age=downstream_age,horizon=h,grid_s=grid,schedules=len(s1),
                continuous_gap=theory['gap'],continuous_local=theory['local'],mainline=theory['mainline'],side=theory['side'],
                paired_ctm_gap=float(pc[1]-pc[0]),paired_queue_gap=float(pq[1]-pq[0]),
                optimal_ctm_gap=gap(gc,sw),optimal_queue_gap=gap(gq,sw),local_ctm_gap=gap(lc,sw),local_queue_gap=gap(lq,sw),
                blocked_schedules=int(blocked.sum()),paired_blocked=bool(pblocked.any()),
                ctm_best_blocked=bool(blocked[np.flatnonzero(sw)[gc[sw].argmin()]] or blocked[np.flatnonzero(~sw)[gc[~sw].argmin()]]))


def summarize(rows):
    def stats(pred,ref):
        x=np.array([r[pred] for r in rows]);y=np.array([r[ref] for r in rows])
        return dict(n=len(x),mae=float(np.mean(abs(x-y))),max_error=float(np.max(abs(x-y))),
                    agreement=int(np.sum((x< -1e-9)==(y< -1e-9))),reference_switch=int(np.sum(y< -1e-9)))
    return dict(continuous_same_plans=stats('continuous_gap','paired_ctm_gap'),
                queue_same_plans=stats('paired_queue_gap','paired_ctm_gap'),
                queue_optimal=stats('optimal_queue_gap','optimal_ctm_gap'),
                continuous_vs_optimal=stats('continuous_gap','optimal_ctm_gap'),
                local_queue_optimal=stats('local_queue_gap','local_ctm_gap'),
                cases_with_blocked_candidates=sum(r['blocked_schedules']>0 for r in rows),
                cases_with_blocked_optima=sum(r['ctm_best_blocked'] for r in rows))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for age in (0,6,12,18,23):
        for tau in (0,2,3,4,5,6):
            rows.append(run_case(2.,4.,tau,age))
    # Independent parameter variation; these are controlled configurations,
    # not random samples of a real traffic distribution.
    for a,b in ((1.,3.),(3.,2.),(3.,5.)):
        for age in (3,15,21):
            for tau in (0,2,4):
                rows.append(run_case(a,b,tau,age))
    primary=rows.copy()
    for age in (0,12,18,23):
        for tau in (0,3,6):
            rows.append(run_case(2.,4.,tau,age,h=65,grid=2))
    with (args.output/'cases.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={'primary':summarize(primary),'longer_horizon':summarize(rows[len(primary):])}
    result['archived_age0']=[r for r in primary if r['a']==2 and r['b']==4 and r['downstream_age']==0]
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
