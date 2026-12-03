"""Unsupervised incident detection (sudden stoppage / blocked approach).

Per approach, per 30 s window we compute: queue length, queue growth, arrival
rate, discharge rate and green fraction. An IsolationForest is fitted on
*normal* operation only; windows scoring as outliers while the approach had
green time are raised as incidents ("queue growing, green given, nothing leaves").
"""
from __future__ import annotations

import pickle

import numpy as np
from sklearn.ensemble import IsolationForest

from .sim import APPROACH_NAMES, GridEnv

WIN = 30


def _snapshot(env: GridEnv):
    return {
        "q": [[len(x) for x in env.queues[i]] for i in range(env.n)],
        "arr": [list(r) for r in env.arrived],
        "dis": [list(r) for r in env.discharged],
        "grn": [list(r) for r in env.green_s],
    }


def features(prev, cur):
    """-> dict[(node, approach)] -> feature vector"""
    out = {}
    for i in range(len(cur["q"])):
        for a in range(4):
            q0, q1 = prev["q"][i][a], cur["q"][i][a]
            arr = cur["arr"][i][a] - prev["arr"][i][a]
            dis = cur["dis"][i][a] - prev["dis"][i][a]
            grn = cur["grn"][i][a] - prev["grn"][i][a]
            out[(i, a)] = np.array([q1, q1 - q0, arr, dis, grn / WIN,
                                    dis / max(grn, 1), q1 / max(dis + 1, 1)], dtype=np.float32)
    return out


def collect_normal(episodes=12, seed0=900):
    from .controllers import ActuatedController
    X = []
    for k in range(episodes):
        env = GridEnv(seed=seed0 + k, demand=0.09 + 0.01 * (k % 7), profile="rush" if k % 2 else "balanced", drain=0)
        c, prev = ActuatedController(), _snapshot(env)
        while env.t < env.horizon:
            env.step(c.act(env))
            if env.t % WIN == 0:
                cur = _snapshot(env)
                X.extend(features(prev, cur).values())
                prev = cur
    return np.array(X)


class IncidentDetector:
    def __init__(self, model: IsolationForest | None = None, min_queue=6, min_green=0.25, cooldown=240):
        self.model, self.min_queue, self.min_green, self.cooldown = model, min_queue, min_green, cooldown
        self._last_alert: dict = {}  # (node, approach) -> t of last alert (avoid re-alerting the same incident)
        self.prev = None
        self.last_t = 0

    @classmethod
    def train(cls, path="models/anomaly.pkl", contamination=0.005):
        X = collect_normal()
        m = IsolationForest(n_estimators=150, contamination=contamination, random_state=0).fit(X)
        with open(path, "wb") as f:
            pickle.dump(m, f)
        return cls(m)

    @classmethod
    def load(cls, path="models/anomaly.pkl"):
        with open(path, "rb") as f:
            return cls(pickle.load(f))

    def update(self, env: GridEnv) -> list[dict]:
        """Call every tick/step; returns new alerts once per 30 s window."""
        if self.prev is None:
            self.prev, self.last_t = _snapshot(env), env.t
            return []
        if env.t - self.last_t < WIN:
            return []
        cur = _snapshot(env)
        feats = features(self.prev, cur)
        self.prev, self.last_t = cur, env.t
        keys = list(feats)
        X = np.array([feats[k] for k in keys])
        score = -self.model.score_samples(X)  # higher = more anomalous
        flag = self.model.predict(X) == -1
        alerts = []
        for (k, s, f, x) in zip(keys, score, flag, X):
            q, _, _, dis, grn = x[0], x[1], x[2], x[3], x[4]
            # domain gate: must be a stoppage, i.e. waiting vehicles + green time but ~no discharge
            if f and q >= self.min_queue and grn >= self.min_green and dis <= 1 \
                    and env.t - self._last_alert.get(k, -10**9) >= self.cooldown:
                self._last_alert[k] = env.t
                alerts.append({"t": env.t, "node": k[0], "approach": APPROACH_NAMES[k[1]],
                               "type": "stoppage", "score": round(float(s), 3), "queue": int(q)})
        return alerts
