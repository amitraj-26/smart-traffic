"""Lightweight urban-grid traffic simulator (queue-based, 1 s resolution).

Stands in for SUMO so the whole pipeline runs anywhere with zero native
dependencies. ``GridEnv`` exposes the same state/action/reward interface an
RL agent would use against SUMO (see ``docs/SUMO.md`` for the adapter plan).

Layout: ``rows x cols`` signalised intersections. Every intersection has four
approaches (N, S, E, W = the side the vehicle arrives from) and two phases:
phase 0 = North/South green, phase 1 = East/West green.
"""
from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass

N, S, E, W = 0, 1, 2, 3
APPROACH_NAMES = ["N", "S", "E", "W"]
# heading (d_row, d_col) of a vehicle that arrives from approach a
HEAD = {N: (1, 0), S: (-1, 0), E: (0, -1), W: (0, 1)}
HEAD_TO_APPROACH = {v: k for k, v in HEAD.items()}
AXIS = {N: 0, S: 0, E: 1, W: 1}  # which phase serves the approach
OBS_DIM = 12


@dataclass
class Vehicle:
    vid: int
    t_spawn: int
    emergency: bool = False


class GridEnv:
    def __init__(
        self,
        rows: int = 2,
        cols: int = 2,
        seed: int = 0,
        horizon: int = 3600,
        drain: int = 900,
        demand: float = 0.13,
        profile: str = "rush",
        link_time: int = 12,
        sat_flow: float = 0.5,
        min_green: int = 10,
        yellow: int = 3,
        decision_dt: int = 5,
        turn_prob: float = 0.2,
    ):
        self.rows, self.cols = rows, cols
        self.n = rows * cols
        self.horizon, self.drain = horizon, drain
        self.demand, self.profile = demand, profile
        self.link_time, self.sat_flow = link_time, sat_flow
        self.min_green, self.yellow = min_green, yellow
        self.decision_dt, self.turn_prob = decision_dt, turn_prob
        self.seed = seed
        self.reset(seed)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.seed = seed
        self.rng = random.Random(self.seed)
        self.spawn_rng = random.Random(self.seed + 7919)  # arrivals identical across controllers (paired comparison)
        self.t = 0
        self._vid = 0
        self.queues = [[deque() for _ in range(4)] for _ in range(self.n)]
        self.credit = [[0.0] * 4 for _ in range(self.n)]
        self.phase = [self.rng.randint(0, 1) for _ in range(self.n)]
        self.since = [0] * self.n
        self.yellow_left = [0] * self.n
        self.pending = [0] * self.n
        self.requested = list(self.phase)
        self.override: dict[int, tuple[int, int]] = {}  # node -> (phase, until_t)
        self.blocked: dict[tuple[int, int], int] = {}  # (node, approach) -> until_t
        self.preempted = [False] * self.n
        self.transit: list = []  # heap of (t_arrive, tie, node, approach, vehicle)
        self.transit_count = [[0] * 4 for _ in range(self.n)]
        self._tie = 0
        # metrics
        self.spawned = 0
        self.completed = 0
        self.travel_times: list[int] = []
        self.emergency_times: list[int] = []
        self.total_wait = 0
        self.stops_log: list[list[int]] = []  # per-second queue totals per node
        self.discharged = [[0] * 4 for _ in range(self.n)]  # cumulative
        self.arrived = [[0] * 4 for _ in range(self.n)]  # cumulative arrivals per approach
        self.green_s = [[0] * 4 for _ in range(self.n)]  # cumulative green seconds per approach
        self._phase_offset = self.rng.uniform(0, 2 * math.pi)
        self.entries = self._entries()
        return self.obs()

    def node(self, r: int, c: int) -> int:
        return r * self.cols + c

    def rc(self, i: int):
        return divmod(i, self.cols)

    def _entries(self):
        e = []
        for r in range(self.rows):
            e.append((self.node(r, 0), W))
            e.append((self.node(r, self.cols - 1), E))
        for c in range(self.cols):
            e.append((self.node(0, c), N))
            e.append((self.node(self.rows - 1, c), S))
        return e

    # ----------------------------------------------------------------- demand
    def demand_multiplier(self, axis: int) -> float:
        if self.profile == "balanced":
            return 1.0
        # "rush": NS peaks first, EW peaks later (tidal flow), with a slow wave
        w = math.cos(2 * math.pi * self.t / self.horizon + self._phase_offset)
        return 1.0 + 0.55 * (w if axis == 0 else -w)

    def _spawn(self):
        if self.t >= self.horizon:
            return
        for node, a in self.entries:
            rate = self.demand * self.demand_multiplier(AXIS[a])
            if self.spawn_rng.random() < rate:
                self._enqueue(node, a, Vehicle(self._vid, self.t))
                self._vid += 1
                self.spawned += 1

    def spawn_emergency(self, node: int, approach: int):
        """Inject an ambulance at the *front* of an approach queue (others yield)."""
        v = Vehicle(self._vid, self.t, emergency=True)
        self._vid += 1
        self.spawned += 1
        self.queues[node][approach].appendleft(v)
        return v

    def block(self, node: int, approach: int, duration: int):
        """Simulate an incident: approach discharges nothing for ``duration`` s."""
        self.blocked[(node, approach)] = self.t + duration

    def _enqueue(self, node, a, v):
        self.arrived[node][a] += 1
        self.queues[node][a].append(v)

    # ---------------------------------------------------------------- control
    def set_override(self, node: int, phase: int, duration: int):
        self.override[node] = (phase, self.t + duration)

    def clear_override(self, node: int):
        self.override.pop(node, None)

    def _forced_phase(self, i: int):
        ov = self.override.get(i)
        if ov and self.t < ov[1]:
            return ov[0], "override"
        if ov:
            del self.override[i]
        for a in range(4):
            if any(v.emergency for v in self.queues[i][a]):
                return AXIS[a], "emergency"
        return None, None

    def _signal_tick(self, i: int):
        forced, why = self._forced_phase(i)
        self.preempted[i] = why == "emergency"
        if self.yellow_left[i] > 0:
            self.yellow_left[i] -= 1
            if self.yellow_left[i] == 0:
                self.phase[i] = self.pending[i]
                self.since[i] = 0
            return
        want = forced if forced is not None else self.requested[i]
        self.since[i] += 1
        if want != self.phase[i] and (forced is not None or self.since[i] >= self.min_green):
            self.yellow_left[i] = self.yellow
            self.pending[i] = want

    def _discharge(self, i: int):
        if self.yellow_left[i] > 0:
            return
        for a in range(4):
            if AXIS[a] != self.phase[i]:
                self.credit[i][a] = 0.0
                continue
            self.green_s[i][a] += 1
            if self.blocked.get((i, a), -1) > self.t:
                continue
            self.credit[i][a] = min(self.credit[i][a] + self.sat_flow, 1.5)
            q = self.queues[i][a]
            while self.credit[i][a] >= 1.0 and q:
                self.credit[i][a] -= 1.0
                self._move(i, a, q.popleft())

    def _move(self, i, a, v):
        self.discharged[i][a] += 1
        hd = HEAD[a]
        if self.rng.random() < self.turn_prob:
            dr, dc = hd
            hd = self.rng.choice([(dc, dr), (-dc, -dr)])
        r, c = self.rc(i)
        nr, nc = r + hd[0], c + hd[1]
        if 0 <= nr < self.rows and 0 <= nc < self.cols:
            na = HEAD_TO_APPROACH[hd]
            nn = self.node(nr, nc)
            self._tie += 1
            heapq.heappush(self.transit, (self.t + self.link_time, self._tie, nn, na, v))
            self.transit_count[nn][na] += 1
        else:  # leaves the network
            self._tie += 1
            heapq.heappush(self.transit, (self.t + self.link_time, self._tie, -1, 0, v))

    def _arrivals(self):
        while self.transit and self.transit[0][0] <= self.t:
            _, _, nn, na, v = heapq.heappop(self.transit)
            if nn < 0:
                self.completed += 1
                tt = self.t - v.t_spawn
                self.travel_times.append(tt)
                if v.emergency:
                    self.emergency_times.append(tt)
            else:
                self.transit_count[nn][na] -= 1
                self.arrived[nn][na] += 1
                (self.queues[nn][na].appendleft if v.emergency else self.queues[nn][na].append)(v)

    # ------------------------------------------------------------------- step
    def tick(self):
        self.t += 1
        self._spawn()
        self._arrivals()
        for i in range(self.n):
            self._signal_tick(i)
            self._discharge(i)
        qt = [sum(len(q) for q in self.queues[i]) for i in range(self.n)]
        self.total_wait += sum(qt)
        self.stops_log.append(qt)

    def step(self, phases):
        """Apply per-intersection desired phases, advance ``decision_dt`` seconds."""
        self.requested = [int(p) for p in phases]
        for _ in range(self.decision_dt):
            self.tick()
        return self.obs(), self.rewards(), self.done()

    def done(self) -> bool:
        if self.t >= self.horizon + self.drain:
            return True
        return self.t >= self.horizon and self.completed >= self.spawned

    # ------------------------------------------------------------ observation
    def queue_lengths(self, i: int):
        return [len(q) for q in self.queues[i]]

    def obs(self):
        out = []
        for i in range(self.n):
            q = [min(len(x) / 20.0, 2.0) for x in self.queues[i]]
            ph = [1.0, 0.0] if self.phase[i] == 0 else [0.0, 1.0]
            tr = [min(x / 10.0, 2.0) for x in self.transit_count[i]]
            out.append(q + ph + [min(self.since[i] / 30.0, 2.0)] + tr + [float(self.yellow_left[i] > 0)])
        return out

    def rewards(self):
        return [-sum(len(q) for q in self.queues[i]) / 20.0 for i in range(self.n)]

    # ---------------------------------------------------------------- metrics
    def metrics(self) -> dict:
        tt = self.travel_times
        return {
            "avg_travel_time_s": sum(tt) / len(tt) if tt else 0.0,
            "avg_wait_per_vehicle_s": self.total_wait / max(self.spawned, 1),
            "spawned": self.spawned,
            "completed": self.completed,
            "throughput_per_hr": self.completed * 3600 / max(self.t, 1),
            "emergency_avg_travel_s": (sum(self.emergency_times) / len(self.emergency_times))
            if self.emergency_times else None,
        }
