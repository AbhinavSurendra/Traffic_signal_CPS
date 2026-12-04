"""Masked double-DQN with target network and experience replay (CPU-friendly)."""
from __future__ import annotations
from collections import deque
from pathlib import Path
import copy
import random
import numpy as np
import torch
from torch import nn
from .core import TrafficConfig, CTMIntersection


class QNet(nn.Module):
    def __init__(self, observation_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(observation_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))
    def forward(self, obs):
        return self.net(obs)


class DQNPolicy:
    def __init__(self, net):
        self.net = net.eval()
    @torch.no_grad()
    def act(self, env):
        logits = self.net(torch.as_tensor(env.observation(), dtype=torch.float32)).numpy()
        logits[~env.signal.legal_actions()] = -1e9
        return int(np.argmax(logits))


def _replay_transition(pending, gamma):
    """Consume the oldest start and use the pending suffix as its return."""
    first_obs, first_action = pending[0][:2]
    _, _, _, next_obs, done, next_mask = pending[-1]
    discounted_reward = sum(gamma ** i * step[2] for i, step in enumerate(pending))
    bootstrap = 0.0 if done else gamma ** len(pending)
    pending.popleft()
    return first_obs, first_action, discounted_reward, next_obs, bootstrap, next_mask


def train_dqn(cfg: TrafficConfig, episodes=160, seed=513, outfile="outputs/dqn.pt",
              episode_horizon=300, warmup=700, learning_rate=7e-4, bootstrap_truncation=False,
              *, n_step=1):
    """Train a masked double-DQN.

    The episode ends only at the time limit; there is no terminal state. With
    bootstrap_truncation=False (original behaviour) the last transition's target
    drops the bootstrap term, as if the system were empty afterwards, while the
    observation carries no time-to-go. True keeps the bootstrap at the time limit
    (Pardo et al., 2018), the standard treatment for a continuing task.
    Multi-step targets use observed rewards under the behavior policy, then
    bootstrap using the masked Double-DQN rule at the final observation.
    """
    if not isinstance(n_step, int) or n_step < 1:
        raise ValueError("n_step must be a positive integer")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    env = CTMIntersection(cfg)
    main = QNet(env.observation_dim)
    target = copy.deepcopy(main)
    opt = torch.optim.Adam(main.parameters(), lr=learning_rate)
    buf = deque(maxlen=40000)
    gamma = 0.995
    batch_size = 64
    step_global = 0
    logs = []
    for epi in range(episodes):
        s = env.reset(seed=seed + epi, profile="variable" if epi%3 else "wave")
        pending = deque()
        reward_sum = 0.
        for t in range(episode_horizon):
            valid = env.signal.legal_actions()
            eps = 0.05 + 0.95 * max(0., 1. - step_global/max(1,episodes*episode_horizon*0.7))
            if random.random() < eps:
                a = int(random.choice(np.flatnonzero(valid)))
            else:
                with torch.no_grad():
                    logits = main(torch.tensor(s, dtype=torch.float32)).numpy()
                    logits[~valid] = -1e9
                    a = int(np.argmax(logits))
            s2, r, done, _ = env.step(a)
            next_mask = env.signal.legal_actions().copy()
            pending.append((s, a, r, s2, done and not bootstrap_truncation, next_mask))
            if len(pending) == n_step:
                buf.append(_replay_transition(pending, gamma))
            if done or t + 1 == episode_horizon:
                while pending:
                    buf.append(_replay_transition(pending, gamma))
            s = s2
            reward_sum += r
            step_global += 1
            if len(buf)>=max(warmup,batch_size) and step_global % 4 == 0:
                batch = random.sample(buf, batch_size)
                st = torch.as_tensor(np.asarray([b[0] for b in batch]),dtype=torch.float32)
                ac = torch.as_tensor([b[1] for b in batch],dtype=torch.long)
                rw = torch.as_tensor([b[2] for b in batch],dtype=torch.float32)
                sp = torch.as_tensor(np.asarray([b[3] for b in batch]),dtype=torch.float32)
                bootstrap = torch.as_tensor([b[4] for b in batch],dtype=torch.float32)
                mk = torch.as_tensor(np.asarray([b[5] for b in batch]),dtype=torch.bool)
                with torch.no_grad():
                    next_a = main(sp).masked_fill(~mk, -1e9).argmax(1, keepdim=True)
                    next_q = target(sp).gather(1,next_a).squeeze(1)
                    expected = rw + bootstrap*next_q
                q = main(st).gather(1,ac[:,None]).squeeze(1)
                loss = nn.functional.smooth_l1_loss(q,expected)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(main.parameters(), 3.0)
                opt.step()
            if step_global % 500 == 0:
                target.load_state_dict(main.state_dict())
        logs.append({"episode": epi, "reward": reward_sum, "vehicles_end": env.total_vehicle_count,
                     "throughput": env.cumulative_departures.sum(), "epsilon": eps})
    p=Path(outfile)
    p.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"state_dict":main.state_dict(), "obs_dim":env.observation_dim,
                "config":vars(cfg), "seed":seed, "episodes":episodes,
                "bootstrap_truncation":bootstrap_truncation, "n_step":n_step}, p)
    return DQNPolicy(main), logs


def load_dqn(path, cfg=None):
    d = torch.load(path,map_location="cpu",weights_only=False)
    if cfg is not None and d["obs_dim"] != 2*cfg.n_cells+11:
        raise ValueError("Checkpoint architecture does not match CTM config")
    model = QNet(d["obs_dim"])
    model.load_state_dict(d["state_dict"])
    return DQNPolicy(model)
