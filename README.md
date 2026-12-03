# AI-Based Adaptive Traffic Management System
**Team ADR Labs · Smart India Hackathon 2025 · PS 25050 — Smart Traffic Management System for Urban Congestion**

A working end-to-end prototype of the pipeline in the idea deck: perception → prediction → RL decision engine →
simulation/validation → control API + operator dashboard.

| Deck component | Where it lives | Status |
|---|---|---|
| Vehicle detection & classification (YOLOv8 / OpenCV), lane queue & flow | `traffic_ai/perception.py` | YOLOv8 backend (optional install) + OpenCV edge fallback; tested on synthetic frames |
| 5–15 min flow forecasting (LSTM) | `traffic_ai/forecast.py` | Trained; beats persistence baseline |
| Incident detection (unsupervised) | `traffic_ai/anomaly.py` | IsolationForest + stoppage gate |
| Multi-agent RL signal control (DQN) + safe fallback | `traffic_ai/rl.py`, `controllers.py` | Parameter-shared Double-DQN + rule-based `SafetyShield` |
| Simulation & validation vs fixed timing | `traffic_ai/sim.py`, `evaluate.py` | Built-in simulator (SUMO adapter plan: `docs/SUMO.md`) |
| Emergency-vehicle priority | `sim.py` (preemption) | Unit-tested |
| Dashboard, alerts, manual override | `server/` | Live web UI |
| API to legacy controllers (NTCIP/JSON) | `GET /api/signal-timings/{id}` | NTCIP-1202-style JSON plan |

## Quick start
```bash
pip install -r requirements.txt
make serve            # -> http://localhost:8000   (models are included in models/)
make test             # 13 tests
make evaluate         # reproduce the benchmark below
make train            # retrain everything from scratch (~8 min on CPU)
```

## Results (12 held-out seeds per scenario, 2×2 grid, 1 h demand + drain; lower travel time is better)
| Scenario | Fixed-time | Actuated heuristic | **RL (DQN + shield)** | RL vs fixed |
|---|---|---|---|---|
| light, balanced | 44.5 s | 38.1 s | **37.7 s** | **−15.4 %** |
| medium, rush-hour | 53.4 s | 40.5 s | **40.3 s** | **−24.4 %** |
| heavy, rush-hour | 94.0 s | 46.9 s | **46.1 s** | **−50.9 %** |
| heavy, balanced | 52.5 s | 46.8 s | **46.6 s** | **−11.3 %** |

* The deck's goal of **≥10 % lower average commute time is met in every scenario** (simulated).
* Be upfront in the pitch: a good *actuated* heuristic captures most of that gain; RL is on par with it
  (0.3–1.6 % better), not dramatically ahead. The big win is adaptive vs. fixed-time.
* Forecast MAE (veh/min, 5 min ahead): LSTM 1.37 vs persistence 1.62. Incident detector: 5/5 injected
  blockages found in 35–65 s, ≈1 false alert in 5 simulated hours.
* Caveat: results are from the built-in simplified simulator (queue model, no lane-changing/gaps). Validate on SUMO
  with real city geometry before quoting figures externally.

## Using the dashboard
Switch controller (Fixed / Actuated / AI) live; the **twin fixed-time network sees identical arrivals**, so the
"wait vs fixed-time" KPI is a fair live comparison. Per intersection: hold N/S or E/W (manual override, auto-expires),
send an ambulance (green wave preemption), or simulate a blockage to see the anomaly alert.

## API
`GET /api/state` · `GET /api/forecast` · `GET /api/signal-timings/{id}` · `POST /api/controller` ·
`POST /api/override` · `DELETE /api/override/{id}` · `POST /api/emergency` · `POST /api/incident` ·
`POST /api/reset` · `POST /api/speed` · interactive docs at `/docs`.

## Using real cameras
```python
from traffic_ai.perception import make_detector, LaneAnalyzer, to_rl_queue
det = make_detector()                       # YOLOv8 if ultralytics installed, else OpenCV motion detector
lanes = {"N": np.array([[x,y],...]), ...}   # draw one polygon per approach on the camera view
q = to_rl_queue(LaneAnalyzer(lanes).analyze(det.detect(frame)))   # -> RL state features
```
## Test on your own traffic video
```bash
pip install -r requirements.txt
python run_video.py demo/demo_traffic.mp4 --lanes demo/demo_lanes.json --no-gui   # sanity check, no window needed
python run_video.py myroad.mp4 --draw                    # click lane polygons on frame 1, then live view
python run_video.py myroad.mp4 --lanes lanes.json --yolo # better detector (pip install ultralytics)
```
Output: `out/annotated.mp4` (boxes, lane counts, signal state) and `out/log.csv` (counts + phase per second).
Tips: use a fixed camera; draw lane polygons only over road area before the stop line; use `--yolo` for real
traffic (the OpenCV fallback loses vehicles that stand still for a long time); `--queue-scale 2` if the camera sees
only part of the queue. The RL policy was trained in simulation, so on video treat its output as a *suggestion* demo.

## Layout
```
traffic_ai/  sim.py controllers.py rl.py forecast.py anomaly.py perception.py evaluate.py
server/      app.py  static/index.html
models/      dqn.pt forecast.pt anomaly.pkl results.json
tests/       sim, perception, API
```
