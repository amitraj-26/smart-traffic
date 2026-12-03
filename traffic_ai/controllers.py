"""Signal controllers: fixed-time baseline, actuated heuristic, RL policy."""
from __future__ import annotations

from .sim import AXIS, GridEnv


class FixedTimeController:
    """Classic pre-timed plan: equal green per axis (default 30 s, incl. yellow)."""

    name = "fixed_time"

    def __init__(self, green: int = 30):
        self.green = green

    def act(self, env: GridEnv, obs=None):
        return [(env.t // self.green) % 2] * env.n


class ActuatedController:
    """Longest-queue-first with downstream pressure (max-pressure style)."""

    name = "actuated"

    def __init__(self, max_green: int = 60):
        self.max_green = max_green

    def act(self, env: GridEnv, obs=None):
        out = []
        for i in range(env.n):
            q = env.queue_lengths(i)
            score = [0.0, 0.0]
            for a in range(4):
                score[AXIS[a]] += q[a] + 0.5 * env.transit_count[i][a]
            cur = env.phase[i]
            other = 1 - cur
            if score[cur] == 0 and score[other] > 0:  # green is wasted -> serve whoever is waiting
                out.append(other)
            elif score[other] > 0 and env.since[i] >= self.max_green:  # starvation guard
                out.append(other)
            else:  # hysteresis: only switch if the other axis is clearly worse off
                out.append(other if score[other] > 1.3 * score[cur] + 1 else cur)
        return out


class RLController:
    """Greedy policy from a trained parameter-shared DQN."""

    name = "rl_dqn"

    def __init__(self, path: str):
        import torch

        from .rl import QNet

        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.net = QNet(ck["obs_dim"], ck["n_actions"], ck["hidden"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.torch = torch

    def act(self, env: GridEnv, obs=None):
        obs = obs if obs is not None else env.obs()
        with self.torch.no_grad():
            q = self.net(self.torch.tensor(obs, dtype=self.torch.float32))
        return q.argmax(dim=1).tolist()


class SafetyShield:
    """Rule-based guard around any policy (RL, ML, ...): bounds the red time of every approach.

    If the axis that is currently red has had vehicles waiting for ``max_red`` seconds,
    the shield overrides the policy and switches. Guarantees no vehicle waits forever.
    """

    def __init__(self, base, max_red: int = 75):
        self.base, self.max_red = base, max_red
        self.name = getattr(base, "name", "policy") + "+shield"

    def act(self, env: GridEnv, obs=None):
        phases = list(self.base.act(env, obs))
        for i in range(env.n):
            other = 1 - env.phase[i]
            waiting = sum(env.queue_lengths(i)[a] for a in range(4) if AXIS[a] == other)
            if waiting > 0 and env.since[i] >= self.max_red - 2 * env.yellow:
                phases[i] = other
        return phases
