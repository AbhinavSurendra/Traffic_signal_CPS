"""Parameter-free two-junction theory: unlimited downstream storage, dry traffic.
No CTM flux or density evolution is used. Both continuous two-plan and
clock-aligned point-queue predictions count departures from the complete route.
"""
import numpy as np


def green_windows(age, green=24, clearance=5, end=200):
    """Mainline green windows with J2 initially A-green, fixed equal greens."""
    if not 0 <= age < green:
        raise ValueError("J2 must initially be in its fixed mainline green")
    return fixed_green_windows(age, green, clearance, end)


def fixed_green_windows(offset, green=24, clearance=5, end=200):
    """Mainline green windows for a phase offset from the start of a fixed cycle."""
    cycle = 2 * (green + clearance)
    if not 0 <= offset < cycle:
        raise ValueError("offset must lie within a complete fixed cycle")
    windows = []
    t = -float(offset)
    while t < end:
        if t + green > 0:
            windows.append((max(0., t), t + green))
        t += cycle
    return windows


def exit_moment(mass, arrival, mu, windows, horizon):
    """Integral of min(exit time,H) over mass of a contiguous rate-mu pulse.

    Queue initially empty; arriving rate equals green service rate. Once the
    leading edge arrives, service never starves before the last mass departs.
    Integrate t*mu over usable green windows; unserved mass contributes H.
    """
    remaining = float(mass)
    cost = 0.
    for lo, hi in windows:
        start, stop = max(lo, arrival), min(hi, horizon)
        duration = min(max(0., stop-start), remaining/mu)
        cost += mu*duration*(start+duration/2)
        remaining -= mu*duration
        if remaining <= 1e-12:
            break
    return cost + max(0., remaining)*horizon


def two_plan_gap(a, b, tau, travel, downstream_age, horizon=40., *,
                 mu=.56, clearance=5., gmin=8., gmax=40., age=12., green=24.,
                 downstream_offset=None):
    """Continuous idealized switch-minus-keep cost with horizon clipping.

    Assumes dry traffic, initially empty A2/B2, no receiving constraint, J1
    initially mainline green and legal complete-service plans. J2 fixed timing.
    Supply downstream_offset for a J2 phase outside the initial mainline green.
    Returns local and global gap plus mainline/side contributions.
    """
    if min(a,b,mu) <= 0 or min(tau,travel) < 0 or not gmin <= age < gmax:
        raise ValueError("invalid mass, time or signal age")
    g_b = max(gmin,b/mu)
    if tau+a/mu > gmax-age or g_b > gmax or max(0.,tau-2*clearance-g_b)+a/mu > gmax:
        raise ValueError("complete-service plans violate max green")
    u_k, u_s = tau, max(tau,2*clearance+g_b)
    v_k, v_s = tau+a/mu+clearance, clearance
    if downstream_offset is None:
        windows = green_windows(downstream_age, green, clearance, horizon)
    else:
        windows = fixed_green_windows(downstream_offset, green, clearance, horizon)
    main = exit_moment(a,u_s+travel,mu,windows,horizon)-exit_moment(a,u_k+travel,mu,windows,horizon)
    unrestricted = [(0.,horizon)]
    side = exit_moment(b,v_s,mu,unrestricted,horizon)-exit_moment(b,v_k,mu,unrestricted,horizon)
    local = exit_moment(a,u_s,mu,unrestricted,horizon)-exit_moment(a,u_k,mu,unrestricted,horizon)+side
    return dict(gap=main+side, local=local, mainline=main, side=side)


def queue_costs(a_arrivals, b, served1, served2, travel_steps, mu=.56):
    """Discrete free-flow delay/point-queue model on the same clock as CTM.

    a_arrivals: known initial free-flow mass arrivals at J1 for each step.
    b: initially service-ready opposing mass. No exogenous arrivals, A2/B2
    initially empty. Internal transfer enters J2 queue after travel_steps.
    served1/2: arrays (schedules,H) with 0=A, 1=B, -1=clearance.
    All queues have unlimited storage; no spillback or fitted correction.
    Returns total and local pre-step vehicle-time for each schedule.
    """
    s1, s2 = np.asarray(served1), np.asarray(served2)
    if s1.ndim != 2 or s1.shape != s2.shape or travel_steps < 1:
        raise ValueError("invalid schedule shapes or delay")
    n,h = s1.shape
    arrivals = np.asarray(a_arrivals,float)
    if arrivals.shape != (h,) or np.any(arrivals < 0) or b < 0 or mu <= 0:
        raise ValueError("invalid arrivals or service")
    total = float(arrivals.sum()+b)
    qa = np.zeros(n); qb = np.full(n,float(b)); q2 = np.zeros(n)
    transfers = np.zeros((n,h)); exits = np.zeros(n); internal = np.zeros(n); sides = np.zeros(n)
    global_cost = np.zeros(n); local_cost = np.zeros(n)
    for t in range(h):
        global_cost += total-exits
        local_cost += total-internal-sides
        qa += arrivals[t]
        if t >= travel_steps:
            q2 += transfers[:,t-travel_steps]
        da = np.minimum(qa,mu)*(s1[:,t]==0)
        db = np.minimum(qb,mu)*(s1[:,t]==1)
        d2 = np.minimum(q2,mu)*(s2[:,t]==0)
        qa -= da; qb -= db; q2 -= d2
        transfers[:,t] = da
        internal += da; sides += db; exits += db+d2
    return global_cost,local_cost
