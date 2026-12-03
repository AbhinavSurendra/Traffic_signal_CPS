#!/usr/bin/env python3
"""Can a network with the DQN's inputs learn to use vehicle positions? (imitation of the exact planner)

The committed DQN behaves like a count-based controller (INVESTIGATION.md §4). This script
separates representation from training signal: the DQN's network (31 inputs, two hidden
layers of 64, masked argmax) is trained by DAgger to imitate the exact full-state planner
(MPC-full: horizon 60 s, 2 s grid, current rate held constant), on the DQN's training
cases (seeds 513-692, profiles as in train_dqn).

Students (same architecture, same teacher, three initialisation seeds each):
  full    the DQN's observation, unchanged;
  counts  the same observation with the density field replaced by the stopped-vehicle view
          (aggregate_view "stopped"): vehicle positions on the road removed.

DAgger: iteration 0 labels the teacher's own trajectories on all 180 training cases;
iterations 1..K roll out the current student on a rotating third of the training cases and
label every visited decision state (both actions legal) with the teacher's action; the
student is retrained on the aggregate (40 epochs, Adam 1e-3, batch 256, cross-entropy). Evaluated on the report's 24
held-out cases (seeds 2101-2112 x {variable, wave}).

Writes outputs/investigation/distill/{episodes.csv, dagger.csv, summary.json} and checkpoints.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from traffic_cps.core import CTMIntersection, TrafficConfig  # noqa: E402
from traffic_cps.evaluation import rollout  # noqa: E402
from traffic_cps.planner import CTMPlanner, aggregate_view  # noqa: E402

OUT = ROOT / "outputs/investigation/distill"
TRAIN = [("variable" if e % 3 else "wave", 513 + e) for e in range(180)]
TEST = [(p, s) for p in ("variable", "wave") for s in range(2101, 2113)]
INPUTS = ("full", "counts")


def features(env, kind):
    obs = env.observation()
    if kind == "counts":
        cfg = env.cfg
        obs = obs.copy()
        obs[:2 * cfg.n_cells] = (aggregate_view(env.density, cfg, "stopped") / cfg.jam_density).flatten()
    return obs


class Student:
    def __init__(self, state_dict, kind):
        import torch
        from traffic_cps.rl import QNet
        torch.set_num_threads(1)
        self.net = QNet(2 * TrafficConfig().n_cells + 11)
        self.net.load_state_dict(state_dict)
        self.net.eval()
        self.kind = kind

    def act(self, env):
        import torch
        legal = env.signal.legal_actions()
        if not legal.all():
            return int(np.flatnonzero(legal)[0])
        with torch.no_grad():
            logits = self.net(torch.as_tensor(features(env, self.kind), dtype=torch.float32)).numpy()
        return int(np.argmax(logits))


def collect(job):
    """Roll out the teacher (state_dict None) or a student; label visited decision states with the teacher."""
    profile, seed, kind, state_dict = job
    teacher = CTMPlanner(horizon=60, grid=2)
    driver = teacher if state_dict is None else Student(state_dict, kind)
    env = CTMIntersection(TrafficConfig()); env.reset(seed=seed, profile=profile)
    X, y = [], []
    while env.t < env.cfg.horizon:
        if env.signal.legal_actions().all():
            a_t = teacher.act(env)
            X.append(np.concatenate([features(env, k) for k in INPUTS]))
            y.append(a_t)
            a = a_t if state_dict is None else driver.act(env)
        else:
            a = driver.act(env)
        env.step(a)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def train(X, y, kind, seed, epochs=40):
    import torch
    from torch import nn
    from traffic_cps.rl import QNet
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    d = X.shape[1] // 2
    Xk = torch.as_tensor(X[:, :d] if kind == "full" else X[:, d:])
    yk = torch.as_tensor(y)
    net = QNet(d)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(yk), generator=g)
        for i in range(0, len(yk), 256):
            b = perm[i:i + 256]
            loss = nn.functional.cross_entropy(net(Xk[b]), yk[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = float((net(Xk).argmax(1) == yk).float().mean())
    return {k: v.clone() for k, v in net.state_dict().items()}, acc


def evaluate(job):
    kind, seed, state_dict, profile, s = job
    rec, _ = rollout(Student(state_dict, kind), TrafficConfig(), seed=s, profile=profile)
    return dict(student=kind, init_seed=seed, profile=profile, seed=s, total_vehicle_seconds=rec["total_vehicle_seconds"],
                service_window_sat=rec["service_window_sat"], boundary_queue_sat=rec["boundary_queue_sat"], switches=rec["switches"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--init-seeds", default="513,514,515")
    ap.add_argument("--workers", type=int, default=18)
    a = ap.parse_args()
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ckpt").mkdir(exist_ok=True)
    seeds = [int(s) for s in a.init_seeds.split(",")]
    t0 = time.time()
    log, ev = [], []
    students = [(kind, seed) for kind in INPUTS for seed in seeds]
    per_iter = len(TRAIN) // 3
    with mp.Pool(a.workers) as pool:
        X0, y0 = zip(*pool.map(collect, [(p, s, None, None) for p, s in TRAIN], chunksize=1))
        base_X, base_y = np.concatenate(X0), np.concatenate(y0)
        print(f"teacher data: {len(base_y)} states, switch fraction {base_y.mean():.3f}, {time.time() - t0:.0f} s", flush=True)
        data = {st: (base_X, base_y) for st in students}
        fitted = dict(zip(students, pool.starmap(train, [(*data[st], *st) for st in students])))
        for it in range(1, a.iterations + 1):
            # each iteration labels a different third of the training cases, rotating
            cases = [TRAIN[(per_iter * (it - 1) + k) % len(TRAIN)] for k in range(per_iter)]
            out = pool.map(collect, [(p, s, kind, fitted[(kind, seed)][0]) for kind, seed in students for p, s in cases], chunksize=1)
            for i, st in enumerate(students):
                Xn = np.concatenate([o[0] for o in out[i * per_iter:(i + 1) * per_iter]])
                yn = np.concatenate([o[1] for o in out[i * per_iter:(i + 1) * per_iter]])
                kind, seed = st
                d = Xn.shape[1] // 2
                pol = Student(fitted[st][0], kind)
                with torch.no_grad():   # agreement of the current student with the teacher on its own states
                    pred = pol.net(torch.as_tensor(Xn[:, :d] if kind == "full" else Xn[:, d:])).argmax(1).numpy()
                log.append(dict(student=kind, init_seed=seed, iteration=it, states=len(yn), on_policy_agreement=float((pred == yn).mean()),
                                train_accuracy=fitted[st][1], dataset=len(data[st][1])))
                print(log[-1], f"{time.time() - t0:.0f} s", flush=True)
                data[st] = (np.concatenate([data[st][0], Xn]), np.concatenate([data[st][1], yn]))
            fitted = dict(zip(students, pool.starmap(train, [(*data[st], *st) for st in students])))
        for (kind, seed), (sd, _) in fitted.items():
            torch.save({"state_dict": sd, "inputs": kind, "init_seed": seed, "iterations": a.iterations}, OUT / "ckpt" / f"{kind}_s{seed}.pt")
        ev = pool.map(evaluate, [(kind, seed, fitted[(kind, seed)][0], p, s) for kind, seed in students for p, s in TEST])
    ev = pd.DataFrame(ev); ev.to_csv(OUT / "episodes.csv", index=False)
    pd.DataFrame(log).to_csv(OUT / "dagger.csv", index=False)
    ref = pd.read_csv(ROOT / "outputs/investigation/spatial_value/episodes.csv")
    ref = ref[ref.n_cells == 10].pivot_table(index=["profile", "seed"], columns="policy", values="total_vehicle_seconds")
    summ = dict(teacher="MPC-full (H 60 s, grid 2 s, current rate)", iterations=a.iterations, init_seeds=seeds,
                references={k: round(float(ref[k].mean()), 1) for k in ("MPC-full", "MPC-stopped", "Max-pressure", "Double-DQN")}, students={})
    for kind, g in ev.groupby("student"):
        per = g.groupby("init_seed").total_vehicle_seconds.mean()
        w = g.groupby(["profile", "seed"]).total_vehicle_seconds.mean()      # seed-averaged student
        summ["students"][kind] = dict(
            mean_vehicle_seconds=round(float(per.mean()), 1), per_init_seed={int(k): round(float(v), 1) for k, v in per.items()},
            vs_mpc_full_pct=round(float(100 * (w - ref["MPC-full"]).mean() / ref["MPC-full"].mean()), 2),
            vs_mpc_stopped_pct=round(float(100 * (w - ref["MPC-stopped"]).mean() / ref["MPC-stopped"].mean()), 2),
            vs_max_pressure_pct=round(float(100 * (w - ref["Max-pressure"]).mean() / ref["Max-pressure"].mean()), 2),
            vs_committed_dqn_pct=round(float(100 * (w - ref["Double-DQN"]).mean() / ref["Double-DQN"].mean()), 2),
            final_on_policy_agreement=round(float(pd.DataFrame(log).query("student == @kind").groupby("init_seed").on_policy_agreement.last().mean()), 3),
            monitors_ok=bool(g.service_window_sat.all() and g.boundary_queue_sat.all()))
    f = ev[ev.student == "full"].groupby(["profile", "seed"]).total_vehicle_seconds.mean()
    c = ev[ev.student == "counts"].groupby(["profile", "seed"]).total_vehicle_seconds.mean()
    d = (f - c).to_numpy()
    rng = np.random.default_rng(513)
    sd_ = np.array([d[f.index.get_level_values(1) == s].mean() for s in np.unique(f.index.get_level_values(1))])
    b = sd_[rng.integers(0, len(sd_), (20000, len(sd_)))].mean(axis=1)
    summ["full_minus_counts"] = dict(mean=round(float(d.mean()), 1), percent=round(float(100 * d.mean() / c.mean()), 2),
                                     ci95_seed_cluster=[round(float(np.percentile(b, 2.5)), 1), round(float(np.percentile(b, 97.5)), 1)],
                                     wins=int((d < 0).sum()), n=len(d))
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
