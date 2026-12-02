import numpy as np
import pytest
from traffic_cps.core import CTMIntersection,TrafficConfig,SignalController,Phase
from traffic_cps.evaluation import rollout
from traffic_cps.policies import FixedTime,MaxPressure
from traffic_cps.bellman import BellmanSwitch,ReducedConfig


def test_cfl_guard():
    with pytest.raises(ValueError):
        TrafficConfig(dx=10,dt=1)


def test_signal_minimum_and_forced_max():
    cfg=TrafficConfig(green_min=4,green_max=9,yellow=2,all_red=2)
    s=SignalController(cfg)
    assert s.legal_actions().tolist()==[True,False]
    for _ in range(4):
        _,phase=s.step(0)
        assert phase==Phase.A_GREEN
    assert s.legal_actions().tolist()==[True,True]
    served,phase=s.step(1)
    assert served is None and phase==Phase.A_YELLOW
    with pytest.raises(ValueError): s.step(1)
    for _ in range(cfg.yellow-1+cfg.all_red): s.step(0)
    assert s.phase==Phase.B_GREEN and s.elapsed==0
    assert s.legal_actions().tolist()==[True,False]
    s=SignalController(cfg)
    for _ in range(cfg.green_max): s.step(0)
    assert s.legal_actions().tolist()==[False,True]


def test_mass_conservation_no_artificial_loss():
    cfg=TrafficConfig(horizon=350,stochastic_arrivals=True)
    env=CTMIntersection(cfg)
    env.reset(seed=123,profile='wave')
    initial=env.total_vehicle_count
    pol=FixedTime(22)
    errors=[]
    for t in range(cfg.horizon):
        _,_,_,info=env.step(pol.act(env))
        errors.append(info['mass_error'])
    assert max(map(abs,errors)) < 1e-9
    assert abs(env.total_vehicle_count-initial-env.cumulative_arrivals.sum()+env.cumulative_departures.sum())<1e-8
    assert np.min(env.density)>=0 and np.max(env.density)<=cfg.jam_density
    assert np.min(env.source_queue)>=0


def test_reproducibility_and_observation():
    cfg=TrafficConfig(horizon=75)
    rec1,trace1=rollout(FixedTime(20),cfg,seed=123)
    rec2,trace2=rollout(FixedTime(20),cfg,seed=123)
    assert rec1==rec2
    assert CTMIntersection(cfg).observation().shape==(2*cfg.n_cells+11,)
    assert all(t['green'] in (-1,0,1) for t in trace1)
    assert rec1['signal_action_sat']


def test_bellman_sanity():
    b=BellmanSwitch(ReducedConfig(),horizon=6)
    assert np.isfinite(b.delta(4.,5.,phase=0,age=10))
    with pytest.raises(ValueError): b.delta(4.,5.,phase=0,age=0)


def test_triangular_flux_and_road_supply_demand():
    cfg=TrafficConfig()
    env=CTMIntersection(cfg)
    rcrit=cfg.critical_density
    assert abs(env.send(rcrit)-cfg.capacity)<1e-12
    assert abs(env.receive(rcrit)-cfg.capacity)<1e-12
    assert abs(env.send(0.0))<1e-12
    assert abs(env.receive(cfg.jam_density))<1e-12
    # Physically identical flux at a constant-density interface
    rho = 0.02
    assert abs(min(env.send(rho),env.receive(rho))-cfg.free_speed*rho) < 1e-12


def test_illegal_phase_switch_rejected():
    env=CTMIntersection()
    with pytest.raises(ValueError):
        env.step(1)  # minimum-green guard
    assert env.t==0


def test_overloaded_boundary_not_claimed_safe():
    cfg=TrafficConfig(horizon=300,stochastic_arrivals=False)
    result,_=rollout(FixedTime(24),cfg,seed=1,profile='constant',demand=[0.45,0.45])
    assert not result['boundary_queue_sat']
    assert result['signal_action_sat'] and result['conflicting_green_sat']
