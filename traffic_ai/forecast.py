"""Short-term traffic-flow forecasting (5 and 15 min ahead) with a small LSTM."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .sim import GridEnv

WINDOW = 15  # minutes of history
HORIZONS = (5, 15)  # minutes ahead (mean veh/min over that horizon)


class FlowLSTM(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, len(HORIZONS))

    def forward(self, x):  # x: (B, WINDOW, 1)
        o, _ = self.lstm(x)
        return self.head(o[:, -1])


def collect_series(episodes=30, seed0=500, controller=None):
    """Per-approach arrivals in 1-minute bins from simulated episodes -> list of arrays."""
    from .controllers import ActuatedController

    controller = controller or ActuatedController()
    series = []
    for k in range(episodes):
        env = GridEnv(seed=seed0 + k, demand=0.08 + 0.1 * ((k * 7) % 10) / 10,
                      profile="rush" if k % 3 else "balanced", drain=0)
        last = [[0] * 4 for _ in range(env.n)]
        bins = [[[] for _ in range(4)] for _ in range(env.n)]
        while env.t < env.horizon:
            env.step(controller.act(env))
            if env.t % 60 == 0:
                for i in range(env.n):
                    for a in range(4):
                        bins[i][a].append(env.arrived[i][a] - last[i][a])
                        last[i][a] = env.arrived[i][a]
        for i in range(env.n):
            for a in range(4):
                series.append(np.array(bins[i][a], dtype=np.float32))
    return series


def make_windows(series):
    X, Y = [], []
    for s in series:
        for t in range(WINDOW, len(s) - max(HORIZONS) + 1):
            X.append(s[t - WINDOW:t])
            Y.append([s[t:t + h].mean() for h in HORIZONS])
    return np.array(X, dtype=np.float32)[..., None], np.array(Y, dtype=np.float32)


def train(path="models/forecast.pt", epochs=60, seed=0, log=print):
    torch.manual_seed(seed)
    series = collect_series()
    split = int(len(series) * 0.8)  # hold out whole series -> honest test
    Xtr, Ytr = make_windows(series[:split])
    Xte, Yte = make_windows(series[split:])
    net = FlowLSTM()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    Xt, Yt = torch.tensor(Xtr), torch.tensor(Ytr)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            idx = perm[i:i + 256]
            loss = nn.functional.mse_loss(net(Xt[idx]), Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(Xte)).numpy()
    mae = np.abs(pred - Yte).mean(0)
    persist = np.abs(Xte[:, -3:, 0].mean(1, keepdims=True) - Yte).mean(0)  # last-3-min mean
    res = {"horizons_min": list(HORIZONS), "lstm_mae": mae.round(3).tolist(),
           "persistence_mae": persist.round(3).tolist(), "n_test": int(len(Xte))}
    log(res)
    torch.save({"state_dict": net.state_dict()}, path)
    return res


class Forecaster:
    def __init__(self, path="models/forecast.pt"):
        self.net = FlowLSTM()
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
        self.net.eval()

    def predict(self, history: list[float]) -> dict:
        """history: last >=15 one-minute arrival counts for one approach (veh/min)."""
        h = np.array(history[-WINDOW:], dtype=np.float32)
        if len(h) < WINDOW:
            h = np.pad(h, (WINDOW - len(h), 0), mode="edge" if len(h) else "constant")
        with torch.no_grad():
            y = self.net(torch.tensor(h[None, :, None])).numpy()[0]
        return {f"{m}min": round(float(max(v, 0)), 2) for m, v in zip(HORIZONS, y)}


if __name__ == "__main__":
    train()
