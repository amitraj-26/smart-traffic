"""FastAPI backend: live simulation + AI controller + dashboard + control API.

Run:  uvicorn server.app:app --port 8000      then open http://localhost:8000
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from traffic_ai.anomaly import IncidentDetector
from traffic_ai.controllers import ActuatedController, FixedTimeController, RLController, SafetyShield
from traffic_ai.forecast import Forecaster
from traffic_ai.sim import APPROACH_NAMES, AXIS, GridEnv

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


def _try(fn, *a):
    try:
        return fn(*a)
    except Exception:
        return None


class Runner:
    """Owns the live environment, a fixed-time 'shadow' twin for comparison, and the AI models."""

    def __init__(self):
        self.lock = threading.RLock()
        rl_path = os.environ.get("RL_MODEL", str(MODELS / "dqn.pt"))
        self.controllers = {"fixed": FixedTimeController(), "actuated": ActuatedController()}
        rl = _try(RLController, rl_path) if Path(rl_path).exists() else None
        if rl:
            self.controllers["rl"] = SafetyShield(rl)  # RL policy + rule-based safety guard
        self.mode = "rl" if rl else "actuated"
        self.forecaster = _try(Forecaster, str(MODELS / "forecast.pt"))
        self.detector_path = str(MODELS / "anomaly.pkl")
        self.speed = 2  # decision steps (5 sim-s each) per 0.2 s wall-clock
        self.running = True
        self.reset(seed=1, demand=0.13, profile="rush")
        threading.Thread(target=self._loop, daemon=True).start()

    # -------------------------------------------------------------- lifecycle
    def reset(self, seed=1, demand=0.13, profile="rush", rows=2, cols=2):
        with self.lock:
            self.params = dict(seed=seed, demand=demand, profile=profile)
            kw = dict(seed=seed, demand=demand, profile=profile, rows=rows, cols=cols, horizon=7200, drain=0)
            self.env, self.shadow = GridEnv(**kw), GridEnv(**kw)
            self.detector = _try(IncidentDetector.load, self.detector_path)
            self.alerts: deque = deque(maxlen=50)
            self.events: deque = deque(maxlen=50)
            self.hist = [[deque(maxlen=60) for _ in range(4)] for _ in range(self.env.n)]
            self._last_arr = [[0] * 4 for _ in range(self.env.n)]
            self.series: deque = deque(maxlen=240)  # (t, ai_wait, base_wait)

    def _log(self, msg):
        self.events.appendleft({"t": self.env.t, "msg": msg})

    def _loop(self):
        while True:
            time.sleep(0.2)
            if not self.running:
                continue
            with self.lock:
                for _ in range(self.speed):
                    self._advance()

    def _advance(self):
        env = self.env
        if env.done():
            self.reset(seed=self.params["seed"] + 1, demand=self.params["demand"], profile=self.params["profile"])
            env = self.env
        ctrl = self.controllers[self.mode]
        env.step(ctrl.act(env))
        self.shadow.step(self.controllers["fixed"].act(self.shadow))
        if env.t % 60 == 0:
            for i in range(env.n):
                for a in range(4):
                    self.hist[i][a].append(env.arrived[i][a] - self._last_arr[i][a])
                    self._last_arr[i][a] = env.arrived[i][a]
        if self.detector:
            for al in self.detector.update(env):
                self.alerts.appendleft({**al, "msg": f"Possible stoppage at I{al['node']} approach {al['approach']} "
                                                      f"(queue {al['queue']}, no discharge on green)"})
        if env.t % 120 == 0:
            self.series.append((env.t, self._wait(env), self._wait(self.shadow)))

    @staticmethod
    def _wait(e):
        return round(e.total_wait / max(e.spawned, 1), 2)

    # ------------------------------------------------------------------ views
    def state(self):
        with self.lock:
            e, sh = self.env, self.shadow
            nodes = []
            for i in range(e.n):
                r, c = e.rc(i)
                ov = e.override.get(i)
                nodes.append({
                    "id": i, "row": r, "col": c, "phase": e.phase[i], "yellow": e.yellow_left[i] > 0,
                    "since": e.since[i],
                    "queues": dict(zip(APPROACH_NAMES, e.queue_lengths(i))),
                    "in_transit": dict(zip(APPROACH_NAMES, e.transit_count[i])),
                    "emergency": [APPROACH_NAMES[a] for a in range(4) if any(v.emergency for v in e.queues[i][a])],
                    "preempted": e.preempted[i],
                    "override": {"phase": ov[0], "remaining_s": max(ov[1] - e.t, 0)} if ov and ov[1] > e.t else None,
                    "blocked": [APPROACH_NAMES[a] for a in range(4) if e.blocked.get((i, a), -1) > e.t],
                })
            ai, base = self._wait(e), self._wait(sh)
            return {
                "t": e.t, "mode": self.mode, "modes": list(self.controllers), "speed": self.speed,
                "running": self.running, "rows": e.rows, "cols": e.cols, "params": self.params,
                "nodes": nodes,
                "kpi": {
                    "avg_wait_s": ai, "baseline_avg_wait_s": base,
                    "improvement_pct": round(100 * (base - ai) / base, 1) if base > 0 and e.t > 300 else None,
                    "queued_now": sum(sum(n["queues"].values()) for n in nodes),
                    "baseline_queued_now": sum(sum(len(q) for q in sh.queues[i]) for i in range(sh.n)),
                    "completed": e.completed, "spawned": e.spawned,
                },
                "series": list(self.series),
                "alerts": list(self.alerts)[:8], "events": list(self.events)[:8],
            }

    def forecast(self):
        with self.lock:
            out = []
            for i in range(self.env.n):
                row = {"node": i}
                for a, name in enumerate(APPROACH_NAMES):
                    h = list(self.hist[i][a])
                    row[name] = {"last_min": h[-1] if h else None,
                                 **(self.forecaster.predict(h) if self.forecaster and len(h) >= 15 else {})}
                out.append(row)
            ready = self.env.t >= 15 * 60
            return {"ready": ready, "unit": "veh/min", "model": "LSTM" if self.forecaster else None, "nodes": out}

    def timings(self, node):
        """NTCIP-1202-style JSON a legacy controller gateway can consume."""
        with self.lock:
            e = self.env
            q = e.queue_lengths(node)
            ns, ew = q[0] + q[1], q[2] + q[3]
            demand = [ns, ew]
            tot = max(sum(demand), 1)
            cycle = 60
            avail = cycle - 2 * e.yellow
            g = [max(e.min_green, round(avail * d / tot)) for d in demand]
            return {
                "intersection": node, "timestamp_s": e.t, "controller_mode": self.mode,
                "current": {"phase": e.phase[node] + 1, "state": "yellow" if e.yellow_left[node] else "green",
                            "elapsed_s": e.since[node]},
                "plan": {
                    "cycle_length_s": cycle,
                    "phases": [
                        {"phaseNumber": 1, "movements": ["N", "S"], "minGreen_s": e.min_green,
                         "recommendedGreen_s": g[0], "yellow_s": e.yellow, "allRed_s": 0},
                        {"phaseNumber": 2, "movements": ["E", "W"], "minGreen_s": e.min_green,
                         "recommendedGreen_s": g[1], "yellow_s": e.yellow, "allRed_s": 0},
                    ],
                },
                "preemption": {"active": e.preempted[node]},
            }


runner = Runner()
app = FastAPI(title="Adaptive Traffic Management System", version="1.0")


class ModeReq(BaseModel):
    mode: str


class OverrideReq(BaseModel):
    node: int
    phase: int = Field(ge=0, le=1, description="0 = N/S green, 1 = E/W green")
    duration_s: int = Field(60, ge=5, le=600)


class ApproachReq(BaseModel):
    node: int
    approach: str = Field(pattern="^[NSEW]$")


class IncidentReq(ApproachReq):
    duration_s: int = Field(240, ge=30, le=900)


class ResetReq(BaseModel):
    seed: int = 1
    demand: float = Field(0.13, ge=0.02, le=0.25)
    profile: str = Field("rush", pattern="^(rush|balanced)$")


class SpeedReq(BaseModel):
    speed: int = Field(ge=0, le=20)


def _node(n):
    if not 0 <= n < runner.env.n:
        raise HTTPException(404, "unknown intersection")


@app.get("/api/state")
def state():
    return runner.state()


@app.get("/api/forecast")
def forecast():
    return runner.forecast()


@app.get("/api/signal-timings/{node}")
def timings(node: int):
    _node(node)
    return runner.timings(node)


@app.post("/api/controller")
def set_mode(r: ModeReq):
    if r.mode not in runner.controllers:
        raise HTTPException(400, f"mode must be one of {list(runner.controllers)}")
    with runner.lock:
        runner.mode = r.mode
        runner._log(f"Controller switched to {r.mode}")
    return {"mode": r.mode}


@app.post("/api/override")
def override(r: OverrideReq):
    _node(r.node)
    with runner.lock:
        runner.env.set_override(r.node, r.phase, r.duration_s)
        runner._log(f"Manual override I{r.node}: {'N/S' if r.phase == 0 else 'E/W'} green for {r.duration_s}s")
    return {"ok": True}


@app.delete("/api/override/{node}")
def clear_override(node: int):
    _node(node)
    with runner.lock:
        runner.env.clear_override(node)
        runner._log(f"Override cleared on I{node}")
    return {"ok": True}


@app.post("/api/emergency")
def emergency(r: ApproachReq):
    _node(r.node)
    with runner.lock:
        a = APPROACH_NAMES.index(r.approach)
        runner.env.spawn_emergency(r.node, a)
        runner.shadow.spawn_emergency(r.node, a)
        runner._log(f"Emergency vehicle detected at I{r.node} approach {r.approach} - preempting")
    return {"ok": True}


@app.post("/api/incident")
def incident(r: IncidentReq):
    """Demo helper: simulate a blocked approach so the anomaly detector can be shown."""
    _node(r.node)
    with runner.lock:
        a = APPROACH_NAMES.index(r.approach)
        runner.env.block(r.node, a, r.duration_s)
        runner.shadow.block(r.node, a, r.duration_s)
        runner._log(f"[demo] blockage injected at I{r.node} approach {r.approach} for {r.duration_s}s")
    return {"ok": True}


@app.post("/api/reset")
def reset(r: ResetReq):
    runner.reset(r.seed, r.demand, r.profile)
    return {"ok": True}


@app.post("/api/speed")
def speed(r: SpeedReq):
    runner.speed = r.speed
    runner.running = r.speed > 0
    return {"speed": r.speed}


@app.get("/api/health")
def health():
    return {"ok": True, "mode": runner.mode, "models": {"rl": "rl" in runner.controllers,
            "forecast": runner.forecaster is not None, "anomaly": runner.detector is not None}}


app.mount("/static", StaticFiles(directory=ROOT / "server" / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(ROOT / "server" / "static" / "index.html")
