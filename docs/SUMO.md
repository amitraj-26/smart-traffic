# Moving from the built-in simulator to SUMO

The deck specifies SUMO for validation. The prototype ships with `traffic_ai/sim.py`, a dependency-free
queue simulator with the same interface an RL agent needs, so everything runs on a laptop. To validate on
real road geometry with SUMO:

1. `pip install eclipse-sumo traci` and build a network (`netgenerate --grid --grid.number=2 ...`).
2. Write `traffic_ai/sumo_env.py` implementing the same surface as `GridEnv`:
   * `obs()` -> per-intersection vector (12 floats, see `sim.OBS_DIM`): use
     `traci.lane.getLastStepHaltingNumber` for queues, `traci.trafficlight.getPhase` for phase.
   * `step(phases)` -> `traci.trafficlight.setPhase(...)` then `traci.simulationStep()` x `decision_dt`.
   * `metrics()` -> average trip time from `traci.simulation.getArrivedIDList` + tripinfo output.
3. `RLController`, `SafetyShield`, `evaluate.py` work unchanged; retrain with `traffic_ai.rl.train`
   passing your env factory to `make_env`.

Domain-randomised training (demand/profile drawn per episode) is already done in `rl.make_env`.
