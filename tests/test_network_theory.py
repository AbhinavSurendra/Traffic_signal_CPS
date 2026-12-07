import numpy as np
import pytest
from traffic_cps.network_theory import green_windows,exit_moment,two_plan_gap,queue_costs
from traffic_cps.network_theory import fixed_green_windows


def test_service_windows_and_clipping():
    assert green_windows(18,end=65)==[(0.,6.),(40.,64.)]
    assert exit_moment(2,10,.5,[(0,6),(40,64)],65)==pytest.approx(84)
    assert exit_moment(2,10,.5,[(0,6),(40,64)],40)==pytest.approx(80)
    assert exit_moment(2,0,.5,[(0,2),(4,8)],10)==pytest.approx(6)


def test_two_plan_reduces_to_local_when_downstream_green():
    # With enough horizon and long downstream green, every A departure is
    # shifted by the same travel time, hence the shift cancels from the gap.
    r=two_plan_gap(2,4,3,10,0,horizon=100,green=90)
    assert r['gap']==pytest.approx(r['local'])
    assert r['gap']==pytest.approx(3.714285714285714)


def test_one_packet_internal_transfer_not_exit():
    a=np.array([1.,0,0,0]); s=np.zeros((1,4),dtype=int)
    g,l=queue_costs(a,0,s,s,2,mu=1.)
    assert g[0]==pytest.approx(3.)
    assert l[0]==pytest.approx(1.)
    s2=s.copy();s2[0,2]=1
    g,_=queue_costs(a,0,s,s2,2,mu=1.)
    assert g[0]==pytest.approx(4.)


def test_downstream_age_reverses_same_local_state():
    early=two_plan_gap(2,4,3,10,0,65)
    late=two_plan_gap(2,4,3,10,18,65)
    assert early['gap']>0 and late['gap']<0
    assert early['local']==pytest.approx(late['local'])


@pytest.mark.parametrize("offset, opening", [(24, 34), (48, 10), (57, 1)])
def test_service_windows_after_current_green(offset, opening):
    assert fixed_green_windows(offset, end=40)[0] == (opening, opening + 24)
