import numpy as np
import pytest
from traffic_cps.network import Corridor, A1, A2, B1, B2
from traffic_cps.network_learning import observation, step_cost, FEATURES


def test_equal_width_and_causal_information_ablations():
    early, late = Corridor(offset=0), Corridor(offset=18)
    for net in (early, late):
        net.signals[0].elapsed = 12
        net.density[A1, -2:] = .03
    for mode in ("local", "supply"):
        np.testing.assert_array_equal(observation(early,mode=mode),
                                      observation(late,mode=mode))
    for mode in ("timing", "both"):
        a,b = (observation(net,mode=mode) for net in (early,late))
        assert a.shape == b.shape == (53,)
        np.testing.assert_array_equal(a[:31],b[:31])
        assert not np.array_equal(a,b)
    late.density[A2] = late.cfg.jam_density
    np.testing.assert_array_equal(observation(early,mode="local"),
                                  observation(late,mode="local"))
    e = observation(late,mode="both")[31:].reshape(2,len(FEATURES))
    assert e[0,1] == 0 and e[0,2] == 1
    assert e[0,3] == pytest.approx(2.)
    assert e[0,4:10].sum() == 1
    assert not e[1].any()
    assert not observation(late,junction=1)[31:].any()


def test_supply_change_visible_only_in_supply_modes():
    open_link,jam = Corridor(offset=12),Corridor(offset=12)
    jam.density[A2] = jam.cfg.jam_density
    for mode in ("local","timing"):
        np.testing.assert_array_equal(observation(open_link,mode=mode),
                                      observation(jam,mode=mode))
    for mode in ("supply","both"):
        assert not np.array_equal(observation(open_link,mode=mode),
                                  observation(jam,mode=mode))


def test_local_and_global_cost_use_same_pre_step_state():
    net=Corridor()
    net.density[A1,-1]=.1
    net.density[A2,-1]=.08
    net.density[B1,-1]=.02
    net.density[B2,-1]=.03
    net.source_queue[:]=[1,2,3]
    info=net.step([0,0],[0.,0.,0.])
    c1=step_cost(info,0,"local")
    c2=step_cost(info,1,"local")
    assert c1==pytest.approx(4.8)
    assert c2==pytest.approx(4.65)
    assert step_cost(info,0,"global")==pytest.approx(c1+c2)
    assert step_cost(info,0,"global")==pytest.approx(net.cost)


def test_downstream_clock_encodes_all_phases_without_forecast_rates():
    for phase, offset in enumerate((0, 24, 27, 29, 53, 56)):
        env = Corridor(rates=(.08, .16, .23), offset=offset + 1)
        obs = observation(env, mode="both")
        np.testing.assert_array_equal(obs[:31], env.view(0, observe_rates=False).observation())
        np.testing.assert_array_equal(obs[35:41], np.eye(6)[phase])
        assert obs[41] == pytest.approx(1 / env.cfg.green_max)


def test_internal_transfer_changes_later_local_cost_without_global_exit():
    env = Corridor()
    env.density[A1, -1] = .05
    before = env.step([0, 0], [0., 0., 0.])
    after = env.step([0, 0], [0., 0., 0.])
    transferred = before["flux"][A1, -1] * env.cfg.dt
    assert transferred > 0
    assert before["sink"].sum() == after["sink"].sum() == 0
    assert step_cost(before) == pytest.approx(step_cost(after))
    assert step_cost(before, objective="local") - step_cost(after, objective="local") == pytest.approx(transferred)
