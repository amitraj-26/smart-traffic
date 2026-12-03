from traffic_ai.sim import GridEnv, N, E, AXIS
from traffic_ai.controllers import FixedTimeController, ActuatedController


def run(env, ctrl):
    while not env.done():
        env.step(ctrl.act(env))
    return env


def in_system(e):
    return sum(len(q) for n in e.queues for q in n) + len(e.transit)


def test_vehicle_conservation():
    e = run(GridEnv(seed=3), ActuatedController())
    assert e.spawned > 500
    assert e.spawned == e.completed + in_system(e)
    assert e.completed == e.spawned  # drain period empties the network


def test_deterministic():
    a = run(GridEnv(seed=5), FixedTimeController()).metrics()
    b = run(GridEnv(seed=5), FixedTimeController()).metrics()
    assert a == b


def test_arrivals_identical_across_controllers():
    a = run(GridEnv(seed=7), FixedTimeController())
    b = run(GridEnv(seed=7), ActuatedController())
    assert a.spawned == b.spawned  # paired comparison is fair


def test_min_green_and_yellow_respected():
    e = GridEnv(seed=1, rows=1, cols=1)
    flips, last = [], e.phase[0]
    for _ in range(60):
        e.requested = [1 - e.phase[0]]  # ask to flip constantly
        for _ in range(5):
            e.tick()  # 1 s resolution so the gap is measured exactly
            if e.phase[0] != last:
                flips.append(e.t)
                last = e.phase[0]
    gaps = [b - a for a, b in zip(flips, flips[1:])]
    assert gaps and min(gaps) >= e.min_green + e.yellow


def test_emergency_preemption_gets_green_fast():
    e = GridEnv(seed=2, rows=1, cols=1, demand=0.12)
    for _ in range(40):
        e.step([0])
    target = E if e.phase[0] == 0 else N  # approach that is currently RED
    e.spawn_emergency(0, target)
    t0 = e.t
    while any(v.emergency for v in e.queues[0][target]) and e.t - t0 < 120:
        e.requested = [1 - AXIS[target]]  # controller asks for the WRONG phase on purpose
        e.tick()
    assert e.t - t0 <= e.yellow + 3  # yellow clearance, then ambulance is discharged first
    for _ in range(30):
        e.tick()
    assert e.emergency_times and e.emergency_times[0] <= e.yellow + 3 + e.link_time + 2


def test_manual_override_beats_controller_and_expires():
    e = GridEnv(seed=4, rows=1, cols=1)
    e.set_override(0, 1, 60)
    for _ in range(6):
        e.step([0])
    assert e.phase[0] == 1
    for _ in range(14):
        e.step([0])
    assert e.phase[0] == 0 or e.yellow_left[0] > 0  # override expired -> controller regains control


def test_blocked_approach_stops_discharge():
    e = GridEnv(seed=6, rows=1, cols=1, demand=0.1)
    e.block(0, N, 600)
    before = e.discharged[0][N]
    for _ in range(100):
        e.step([0])
    assert e.discharged[0][N] == before
    assert len(e.queues[0][N]) > 3


def test_adaptive_beats_fixed_on_rush_demand():
    f = run(GridEnv(seed=11, demand=0.14, profile="rush"), FixedTimeController()).metrics()
    a = run(GridEnv(seed=11, demand=0.14, profile="rush"), ActuatedController()).metrics()
    assert a["avg_travel_time_s"] < f["avg_travel_time_s"]


def test_safety_shield_prevents_starvation():
    from traffic_ai.controllers import SafetyShield

    class Stubborn:  # a broken policy that never leaves phase 0
        def act(self, env, obs=None):
            return [0] * env.n

    e = GridEnv(seed=8, rows=1, cols=1, demand=0.06)
    ctrl = SafetyShield(Stubborn(), max_red=60)
    worst = 0
    while not e.done():
        e.step(ctrl.act(e))
    assert e.completed == e.spawned
