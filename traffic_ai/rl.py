"""Parameter-shared multi-agent DQN: each intersection is an agent, one shared net.

State : queue lengths, in-transit vehicles, current phase, time-in-phase.
Action: which phase should be green (0 = N/S, 1 = E/W); env enforces min-green & yellow.
Reward: negative queue length (proxy for minimising waiting time).
"""
from __future__ import annotations

import json
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from .sim import OBS_DIM, GridEnv


class QNet(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_actions=2, hidden=64):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.f(x)


def make_env(seed: int, rows=2, cols=2, **kw) -> GridEnv:
    rng = random.Random(seed)
    return GridEnv(rows=rows, cols=cols, seed=seed, demand=rng.uniform(0.09, 0.18),
                   profile=rng.choice(["rush", "rush", "rush", "balanced"]), **kw)


def train(episodes=120, out="models/dqn.pt", seed=0, hidden=64, gamma=0.95, lr=1e-3,
          batch=128, buffer=60000, log=print):
    torch.manual_seed(seed)
    random.seed(seed)
    net, tgt = QNet(hidden=hidden), QNet(hidden=hidden)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    buf: deque = deque(maxlen=buffer)
    steps, hist, t0 = 0, [], time.time()
    for ep in range(episodes):
        env = make_env(1000 + ep)
        obs = env.obs()
        eps = max(0.05, 1.0 - ep / (0.6 * episodes))
        done = False
        while not done:
            if random.random() < eps:
                acts = [random.randint(0, 1) for _ in range(env.n)]
            else:
                with torch.no_grad():
                    acts = net(torch.tensor(obs, dtype=torch.float32)).argmax(1).tolist()
            nobs, rew, done = env.step(acts)
            for i in range(env.n):
                buf.append((obs[i], acts[i], rew[i], nobs[i], float(done)))
            obs = nobs
            steps += 1
            if len(buf) >= 1000:
                b = random.sample(buf, batch)
                s, a, r, s2, d = (torch.tensor(np.array(x), dtype=torch.float32) for x in zip(*b))
                q = net(s).gather(1, a.long().unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    # double DQN target
                    a2 = net(s2).argmax(1, keepdim=True)
                    y = r + gamma * (1 - d) * tgt(s2).gather(1, a2).squeeze(1)
                loss = nn.functional.smooth_l1_loss(q, y)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
            if steps % 250 == 0:
                tgt.load_state_dict(net.state_dict())
        m = env.metrics()
        hist.append({"episode": ep, "eps": round(eps, 3), **{k: round(v, 2) if v else v for k, v in m.items()}})
        if ep % 10 == 0 or ep == episodes - 1:
            log(f"ep {ep:3d} eps={eps:.2f} travel={m['avg_travel_time_s']:.1f}s "
                f"wait={m['avg_wait_per_vehicle_s']:.1f}s ({time.time()-t0:.0f}s)")
    import os
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "obs_dim": OBS_DIM, "n_actions": 2, "hidden": hidden}, out)
    with open(out.replace(".pt", "_history.json"), "w") as f:
        json.dump(hist, f)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--out", default="models/dqn.pt")
    a = ap.parse_args()
    train(a.episodes, a.out)
