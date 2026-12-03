"""Tests for the arrival-curve delay balance and the platoon arrival profile (Dec 2026)."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from traffic_cps.arrival_rule import ArrivalCurveRule, arrival_curve, plan_costs
from traffic_cps.core import CTMIntersection, TrafficConfig
from traffic_cps.evaluation import rollout
from traffic_cps.policies import MaxPressure

ROOT = Path(__file__).resolve().parents[1]


def _place(cfg, n, k, density):
    """n vehicles at the given density, front k cells upstream of the stop-line cell."""
    rho, c, rem = np.zeros(cfg.n_cells), cfg.n_cells - 1 - k, float(n)
    while rem > 1e-12:
        put = min(rem, density * cfg.dx)
        rho[c], rem, c = put / cfg.dx, rem - put, c - 1
    return rho


def _env(cfg, rhoA, rhoB, lam=(0., 0.), elapsed=8):
    env = CTMIntersection(cfg)
    env.reset(seed=0, demand=list(lam), profile="constant")
    env.density[0], env.density[1] = rhoA, rhoB
    env.signal.elapsed = elapsed
    return env


# ---------- arrival curves -----------------------------------------------------------
def test_arrival_curve_views_and_mass():
    cfg = TrafficConfig()
    rng = np.random.default_rng(1)
    rho = rng.uniform(0, cfg.jam_density, cfg.n_cells)
    T, q0, lam = 80, 3.0, 0.2
    full = arrival_curve(rho, q0, lam, cfg, T, "full")
    travel = cfg.n_cells
    assert full.sum() == pytest.approx(rho.sum() * cfg.dx + q0 + lam * (T - travel))
    congested = rho > cfg.critical_density + 1e-12
    stopped = arrival_curve(rho, q0, lam, cfg, T, "stopped")
    assert stopped[0] == pytest.approx(rho[congested].sum() * cfg.dx)
    assert stopped.sum() == pytest.approx(full.sum() - rho[~congested].sum() * cfg.dx)
    stopline = arrival_curve(rho, q0, lam, cfg, T, "stopline")
    assert stopline[0] == pytest.approx(rho.sum() * cfg.dx) and stopline[1:travel].sum() == 0


def test_free_flow_vehicle_arrives_after_its_travel_time():
    cfg = TrafficConfig()
    rho = np.zeros(cfg.n_cells); rho[3] = 0.02           # free flow, 6 cells upstream of the stop-line cell
    a = arrival_curve(rho, 0., 0., cfg, 20)
    assert np.flatnonzero(a).tolist() == [cfg.n_cells - 1 - 3]


# ---------- plan costs -----------------------------------------------------------------
def test_plan_costs_red_queue_only():
    """Green side empty, n_B queued on red, nothing else: every second of waiting costs n_B."""
    cfg = TrafficConfig()
    T, nB = 60, 4.0
    a_g, a_r = np.zeros(T), np.zeros(T); a_r[0] = nB
    cost = plan_costs(a_g, a_r, cfg, elapsed=8, horizon=T)
    L, mu = cfg.yellow + cfg.all_red, cfg.saturation_rate
    q, ref = nB, 0.
    for t in range(T):                                    # plan 0 by hand
        if t >= L:
            q -= min(q, mu)
        ref += q
    assert cost[0] == pytest.approx(ref)
    assert np.allclose(np.diff(cost[:10]), nB)            # each second of delay adds n_B vehicle-s


# ---------- decisions in the matched platoon states ---------------------------------
@pytest.mark.parametrize("nA,nB", [(1, 4), (2, 8), (3, 6), (4, 16)])
def test_green_side_platoon_follows_tau_star(nA, nB):
    cfg = TrafficConfig(n_cells=40, stochastic_arrivals=False)
    L = cfg.yellow + cfg.all_red
    tau_star = nA * (2 * L + max(cfg.green_min - nB / cfg.saturation_rate, 0.)) / (nA + nB)
    rule = ArrivalCurveRule("full")
    switch = [rule.act(_env(cfg, _place(cfg, nA, k, cfg.critical_density), _place(cfg, nB, 0, cfg.jam_density)))
              for k in range(0, 25)]
    boundary = switch.index(1)
    assert all(switch[boundary:]) and not any(switch[:boundary])
    assert abs(boundary - math.ceil(tau_star)) <= 1
    # the stop-line view puts the platoon at the stop line and keeps the green
    stopline = ArrivalCurveRule("stopline")
    assert stopline.act(_env(cfg, _place(cfg, nA, 20, cfg.critical_density), _place(cfg, nB, 0, cfg.jam_density))) == 0


@pytest.mark.parametrize("nB", [2, 4, 8])
def test_red_side_platoon_switch_leads_by_lost_time(nB):
    cfg = TrafficConfig(n_cells=40, stochastic_arrivals=False)
    L = cfg.yellow + cfg.all_red
    rule = ArrivalCurveRule("full")
    switch = [rule.act(_env(cfg, np.zeros(cfg.n_cells), _place(cfg, nB, k, cfg.critical_density))) for k in range(25)]
    assert [k for k, s in enumerate(switch) if s] == list(range(0, L + 1))


def test_per_approach_views():
    cfg = TrafficConfig(n_cells=40, stochastic_arrivals=False)
    # green-side platoon well beyond tau*: the full view switches; hiding green-side positions keeps
    env = _env(cfg, _place(cfg, 2, 15, cfg.critical_density), _place(cfg, 8, 0, cfg.jam_density))
    assert ArrivalCurveRule(("full", "full")).act(env) == ArrivalCurveRule("full").act(env) == 1
    assert ArrivalCurveRule(("full", "stopped")).act(env) == 1          # green positions are what matter here
    assert ArrivalCurveRule(("stopped", "full")).act(env) == 1          # moving vehicles unseen: nothing to wait for
    with pytest.raises(ValueError):
        ArrivalCurveRule(("full", "nonsense"))


def test_rule_respects_signal_automaton():
    cfg = TrafficConfig()
    env = CTMIntersection(cfg); env.reset(seed=7)
    rule = ArrivalCurveRule("full")
    for _ in range(300):
        a = rule.act(env)
        assert env.signal.legal_actions()[a]
        env.step(a)


# ---------- platoon arrival profile -----------------------------------------------------
def test_platoon_profile_mean_rate_and_visibility():
    cfg = TrafficConfig(stochastic_arrivals=False)
    env = CTMIntersection(cfg)
    base = np.array([0.15, 0.24])
    env.reset(seed=3, demand=base, profile="platoon", platoon=dict(burst=1.0, cycle=60, mu_up=0.5))
    inten = np.array([env.arrival_intensity(t) for t in range(600)])
    assert np.allclose(inten.mean(axis=0), base, atol=0.01)
    assert set(np.round(np.unique(inten), 9)) <= {0.0, 0.5}
    assert np.allclose(env.demand_rate(), base)          # controllers see only the mean rate
    half = CTMIntersection(cfg); half.reset(seed=3, demand=base, profile="platoon", platoon=dict(burst=0.5))
    assert np.allclose(np.array([half.arrival_intensity(t) for t in range(600)]).mean(axis=0), base, atol=0.01)
    with pytest.raises(ValueError):
        env.reset(seed=3, demand=base, profile="variable", platoon=dict(burst=1.0))
    with pytest.raises(ValueError):
        env.reset(seed=3, demand=[0.6, 0.2], profile="platoon")


def test_default_profiles_unchanged():
    """The report's held-out arrival streams are untouched: max-pressure reproduces the stored metrics."""
    ref = pd.read_csv(ROOT / "outputs/final/episode_metrics.csv")
    ref = ref[ref.policy == "Max-pressure"].set_index(["profile", "seed"]).total_vehicle_seconds
    for profile, seed in [("variable", 2101), ("wave", 2107)]:
        rec, _ = rollout(MaxPressure(8), TrafficConfig(), seed=seed, profile=profile)
        assert rec["total_vehicle_seconds"] == pytest.approx(ref[(profile, seed)], rel=0, abs=1e-9)


def test_unsignalized_reference_bounds_every_controller():
    from traffic_cps.evaluation import unsignalized_reference
    for n, kw in ((10, dict(profile="variable")), (40, dict(profile="platoon", demand=[0.2, 0.15], platoon=dict(burst=1.0)))):
        cfg = TrafficConfig(n_cells=n)
        ref = unsignalized_reference(cfg, seed=2103, **kw)
        for pol in (MaxPressure(8), ArrivalCurveRule("full")):
            rec, _ = rollout(pol, cfg, seed=2103, **kw)
            assert 0 < ref < rec["total_vehicle_seconds"]
    zero = unsignalized_reference(TrafficConfig(), seed=1, profile="constant", demand=[0., 0.])
    assert zero == 0.
