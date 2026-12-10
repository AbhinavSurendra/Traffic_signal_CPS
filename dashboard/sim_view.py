"""Live signal simulation: run the real CTM + signal automaton under a policy and animate it."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from traffic_cps.core import CTMIntersection, Phase, TrafficConfig  # noqa: E402
from traffic_cps.policies import FixedTime, GreedyService, MaxPressure  # noqa: E402

CKPT = ROOT / "outputs" / "final" / "dqn.pt"
_CFG = json.loads((ROOT / "outputs" / "final" / "experiment_config.json").read_text())
CFG = TrafficConfig(**_CFG["traffic_config"])
# Baseline settings that were selected on validation seeds in the committed run.
FIXED_G = int(_CFG.get("selected_fixed_baseline", "Fixed-time g=24").split("=")[-1])
MP_M = float(_CFG.get("selected_pressure_baseline", "Max-pressure m=8").split("=")[-1])

POLICY_NAMES = ["Double-DQN (committed checkpoint)", f"Max-pressure (margin {MP_M:g})",
                f"Fixed-time ({FIXED_G} s green)", "Greedy queue service"]
PHASE_LABEL = {0: "A green", 1: "A yellow", 2: "all-red → B", 3: "B green", 4: "B yellow", 5: "all-red → A"}
GREEN, YELLOW, RED = "#2ca02c", "#f2c200", "#d62728"
LANE_A, LANE_B = "#1f77b4", "#ff7f0e"
STOP = 8.0            # stop line sits this far before the intersection centre
ROAD = CFG.n_cells * CFG.dx
QUEUE_DRAW = 12       # source-queue vehicles drawn behind the road (rest shown as a number)
SPACING = 7.5         # drawn bumper-to-bumper spacing for the external queue (m)


def make_policy(name: str):
    if name.startswith("Double-DQN"):
        from traffic_cps.rl import load_dqn  # torch is only needed for this policy
        return load_dqn(CKPT, CFG)
    if name.startswith("Max-pressure"):
        return MaxPressure(MP_M)
    if name.startswith("Fixed-time"):
        return FixedTime(FIXED_G)
    return GreedyService()


def run_episode(policy_name: str, seed: int, profile: str, demand, horizon: int):
    """Run one episode; return per-step frames of everything needed to draw it."""
    cfg = TrafficConfig(**{**_CFG["traffic_config"], "horizon": horizon})
    env = CTMIntersection(cfg)
    env.reset(seed=seed, profile=profile, demand=demand)
    pol = make_policy(policy_name)
    rows = [snapshot(env, None, 0)]
    for _ in range(horizon):
        a = pol.act(env)
        _, _, _, info = env.step(a)
        rows.append(snapshot(env, info, a))
    return rows


def snapshot(env, info, action):
    return dict(
        t=env.t, density=env.density.copy(), queue=env.source_queue.copy(),
        phase=int(env.signal.phase), elapsed=int(env.signal.elapsed), action=action,
        in_system=env.total_vehicle_count, vs=env.total_vehicle_seconds,
        arr=env.cumulative_arrivals.copy(), dep=env.cumulative_departures.copy(),
        rate=env.arrival_intensity().copy())


def head_colors(phase: int):
    a = GREEN if phase == 0 else YELLOW if phase == 1 else RED
    b = GREEN if phase == 3 else YELLOW if phase == 4 else RED
    return a, b


def place_vehicles(rho: np.ndarray, dx: float):
    """Distances from the stop line (m) of each vehicle, from the cumulative count in the CTM cells.

    Vehicle k sits where the cumulative mass measured from the stop line crosses k + 1/2, so
    positions are consistent with the cell densities (mass is conserved, jams look like jams).
    """
    mass = rho[::-1] * dx                      # stop-line cell first
    cum = np.concatenate([[0.], np.cumsum(mass)])
    n = int(np.floor(cum[-1] + 0.5))
    out = []
    for k in range(n):
        target = k + 0.5
        j = min(np.searchsorted(cum, target, side="right") - 1, len(mass) - 1)
        frac = (target - cum[j]) / max(mass[j], 1e-12)
        out.append((j + min(max(frac, 0), 1)) * dx)
    return np.array(out)


def xy_a(d):   # approach A travels west → east along y = -2.5 (right-hand lane offset)
    return -STOP - np.asarray(d), np.full(len(d), -3.0)


def xy_b(d):   # approach B travels south → north along x = +2.5
    return np.full(len(d), 3.0), -STOP - np.asarray(d)


def frame_traces(row, cfg=CFG):
    va = place_vehicles(row["density"][0], cfg.dx)
    vb = place_vehicles(row["density"][1], cfg.dx)
    qa = ROAD + SPACING * (1 + np.arange(min(QUEUE_DRAW, int(round(row["queue"][0])))))
    qb = ROAD + SPACING * (1 + np.arange(min(QUEUE_DRAW, int(round(row["queue"][1])))))
    ax, ay = xy_a(va); bx, by = xy_b(vb)
    qax, qay = xy_a(qa); qbx, qby = xy_b(qb)
    ca, cb = head_colors(row["phase"])
    return [
        dict(x=ax, y=ay), dict(x=bx, y=by), dict(x=qax, y=qay), dict(x=qbx, y=qby),
        dict(x=[-STOP - 4], y=[-3.0 + 9], marker=dict(color=ca)),
        dict(x=[3.0 + 9], y=[-STOP - 4], marker=dict(color=cb)),
    ]


def road_shapes(xoff):
    """Static drawing of the two roads and stop lines (shape coordinates are in each subplot's axes)."""
    w = 7.0
    shapes = []
    L = ROAD + SPACING * (QUEUE_DRAW + 3)
    for (x0, x1, y0, y1) in [(-L, 40, -w, w), (-w, w, -L, 40)]:
        shapes.append(dict(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor="#3a3a3a", line_width=0, layer="below"))
    shapes.append(dict(type="rect", x0=-w, x1=w, y0=-w, y1=w, fillcolor="#4a4a4a", line_width=0, layer="below"))
    shapes.append(dict(type="line", x0=-STOP, x1=-STOP, y0=-w, y1=0, line=dict(color="white", width=3)))
    shapes.append(dict(type="line", x0=0, x1=w, y0=-STOP, y1=-STOP, line=dict(color="white", width=3)))
    return shapes


def caption(row, cfg=CFG):
    lab = PHASE_LABEL[row["phase"]]
    return (f"t = {row['t']} s · {lab} ({row['elapsed']} s)<br>"
            f"queue A {row['queue'][0]:.1f} · B {row['queue'][1]:.1f} · in system {row['in_system']:.1f} veh<br>"
            f"cost so far {row['vs']:.0f} veh·s · exited {row['dep'].sum():.0f}")


def build_figure(runs: dict, step: int = 1, ms: int = 120):
    names = list(runs)
    n = len(names)
    fig = make_subplots(rows=1, cols=n, subplot_titles=names, horizontal_spacing=0.04)
    L = ROAD + SPACING * (QUEUE_DRAW + 3)
    styles = [dict(color=LANE_A, size=8, symbol="square"), dict(color=LANE_B, size=8, symbol="square"),
              dict(color=LANE_A, size=7, symbol="square-open"), dict(color=LANE_B, size=7, symbol="square-open"),
              dict(size=20, line=dict(color="white", width=2)), dict(size=20, line=dict(color="white", width=2))]
    nm = ["approach A", "approach B", "A source queue", "B source queue", "signal A", "signal B"]
    shapes, annos = [], []
    for c, name in enumerate(names, start=1):
        first = frame_traces(runs[name][0])
        for tr, sty, lab in zip(first, styles, nm):
            fig.add_trace(go.Scatter(x=tr["x"], y=tr["y"], mode="markers", name=lab,
                                     marker={**sty, **tr.get("marker", {})}, showlegend=(c == 1 and lab not in ("signal A", "signal B")),
                                     legendgroup=lab, hoverinfo="skip"), row=1, col=c)
        fig.update_xaxes(range=[-L, 45], visible=False, scaleanchor=f"y{c if c > 1 else ''}", row=1, col=c)
        fig.update_yaxes(range=[-L, 45], visible=False, row=1, col=c)
        for s in road_shapes(0):
            s = dict(s); s["xref"] = f"x{c if c > 1 else ''}"; s["yref"] = f"y{c if c > 1 else ''}"
            shapes.append(s)
        ref = f"x{c if c > 1 else ''}"
        annos.append(dict(x=-L + 8, y=-L + 8, xref=ref, yref=ref.replace("x", "y"), showarrow=False,
                          xanchor="left", yanchor="bottom", text=caption(runs[name][0]), align="left",
                          font=dict(size=13, color="#222"), bgcolor="rgba(255,255,255,0.75)"))
    T = len(runs[names[0]])
    idx = list(range(0, T, step))
    frames = []
    for t in idx:
        data, ann = [], []
        for c, name in enumerate(names, start=1):
            data += [go.Scatter(x=tr["x"], y=tr["y"], marker={**sty, **tr.get("marker", {})})
                     for tr, sty in zip(frame_traces(runs[name][t]), styles)]
            ann.append({**annos[c - 1], "text": caption(runs[name][t])})
        frames.append(go.Frame(data=data, name=str(t), traces=list(range(6 * n)), layout=dict(annotations=list(fig.layout.annotations[:n]) + ann)))
    fig.frames = frames
    fig.update_layout(
        shapes=shapes, annotations=list(fig.layout.annotations) + annos, height=620 if n == 1 else 560,
        margin=dict(l=10, r=10, t=90, b=90), plot_bgcolor="#e9ecef",
        legend=dict(orientation="h", y=1.16, x=0),
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=-0.02, xanchor="left", yanchor="top",
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=ms, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                                   dict(label="⏸ Pause", method="animate",
                                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))])])],
        sliders=[dict(active=0, x=0.18, len=0.8, y=-0.02, currentvalue=dict(prefix="t = ", suffix=" s"),
                      steps=[dict(label=str(t), method="animate",
                                  args=[[str(t)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for t in idx])])
    return fig
