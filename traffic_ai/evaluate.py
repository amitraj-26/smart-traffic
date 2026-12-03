"""Benchmark: fixed-time vs actuated heuristic vs RL on held-out seeds (never seen in training)."""
from __future__ import annotations

import argparse
import json
import statistics as st

from .controllers import ActuatedController, FixedTimeController, RLController, SafetyShield
from .sim import GridEnv

SCENARIOS = [  # (label, demand, profile)
    ("light-balanced", 0.10, "balanced"),
    ("medium-rush", 0.13, "rush"),
    ("heavy-rush", 0.16, "rush"),
    ("heavy-balanced", 0.16, "balanced"),
]


def run_episode(ctrl, seed, demand, profile):
    env = GridEnv(seed=seed, demand=demand, profile=profile)
    obs = env.obs()
    done = False
    while not done:
        obs, _, done = env.step(ctrl.act(env, obs))
    return env.metrics()


def evaluate(model="models/dqn.pt", seeds=range(2000, 2012), log=print):
    ctrls = {"fixed_time": FixedTimeController(), "actuated": ActuatedController(), "rl_dqn": SafetyShield(RLController(model))}
    res = {}
    for label, dem, prof in SCENARIOS:
        res[label] = {}
        for name, c in ctrls.items():
            ms = [run_episode(c, s, dem, prof) for s in seeds]
            tt = [m["avg_travel_time_s"] for m in ms]
            res[label][name] = {
                "travel_time_s": round(st.mean(tt), 2),
                "travel_time_sd": round(st.pstdev(tt), 2),
                "wait_per_vehicle_s": round(st.mean(m["avg_wait_per_vehicle_s"] for m in ms), 2),
                "throughput_per_hr": round(st.mean(m["throughput_per_hr"] for m in ms), 1),
                "unfinished_vehicles": sum(m["spawned"] - m["completed"] for m in ms),
            }
        f, r = res[label]["fixed_time"]["travel_time_s"], res[label]["rl_dqn"]["travel_time_s"]
        a = res[label]["actuated"]["travel_time_s"]
        res[label]["rl_vs_fixed_pct"] = round(100 * (f - r) / f, 1)
        res[label]["rl_vs_actuated_pct"] = round(100 * (a - r) / a, 1)
        log(f"{label:15s} fixed={f:6.1f}s actuated={a:6.1f}s rl={r:6.1f}s  "
            f"RL vs fixed {res[label]['rl_vs_fixed_pct']:+.1f}%  vs actuated {res[label]['rl_vs_actuated_pct']:+.1f}%")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/dqn.pt")
    ap.add_argument("--out", default="models/results.json")
    a = ap.parse_args()
    r = evaluate(a.model)
    json.dump(r, open(a.out, "w"), indent=2)
