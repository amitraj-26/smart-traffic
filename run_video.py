"""Run the pipeline on a real traffic video: detect vehicles -> count per lane -> RL picks signal phase.

Examples
  python run_video.py road.mp4 --draw                 # click lane polygons, saves lanes.json, shows live window
  python run_video.py road.mp4 --lanes lanes.json     # reuse saved lanes
  python run_video.py road.mp4 --lanes lanes.json --no-gui   # headless: writes out/annotated.mp4 + out/log.csv
  python run_video.py road.mp4 --lanes lanes.json --yolo     # use YOLOv8 (pip install ultralytics)

Lane names are the 4 approaches N, S, E, W. Draw only the ones visible in your video (press S to skip the rest).
A single road camera usually shows 1-2 approaches: e.g. draw N and S for a straight road (N/S = phase 0).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

from traffic_ai.controllers import RLController
from traffic_ai.perception import LaneAnalyzer, make_detector, MotionDetector
from traffic_ai.sim import AXIS, APPROACH_NAMES

COL = {"green": (80, 200, 80), "red": (60, 60, 230), "yellow": (0, 200, 240)}


def draw_lanes(frame):
    """Interactive: left-click points, ENTER = finish lane, S = skip approach, BACKSPACE = undo last point."""
    lanes = {}
    for name in APPROACH_NAMES:
        pts = []
        win = "Draw lanes"

        def cb(ev, x, y, *_):
            if ev == cv2.EVENT_LBUTTONDOWN:
                pts.append([x, y])

        cv2.namedWindow(win)
        cv2.setMouseCallback(win, cb)
        while True:
            vis = frame.copy()
            for n, p in lanes.items():
                cv2.polylines(vis, [np.array(p, np.int32)], True, (0, 200, 255), 2)
            for p in pts:
                cv2.circle(vis, tuple(p), 4, (0, 0, 255), -1)
            if len(pts) > 1:
                cv2.polylines(vis, [np.array(pts, np.int32)], False, (0, 0, 255), 2)
            cv2.putText(vis, f"Lane {name}: click corners, ENTER=done, S=skip, BACKSPACE=undo", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow(win, vis)
            k = cv2.waitKey(30) & 0xFF
            if k in (13, 10) and len(pts) >= 3:
                lanes[name] = [list(p) for p in pts]
                break
            if k in (ord("s"), ord("S")):
                break
            if k == 8 and pts:
                pts.pop()
    cv2.destroyAllWindows()
    return lanes


class VirtualSignal:
    """Mimics a real signal head: min green + yellow clearance; RL proposes the phase every 5 s."""

    def __init__(self, min_green=10, yellow=3):
        self.phase, self.since, self.yellow_left, self.pending = 0, 0, 0, 0
        self.min_green, self.yellow = min_green, yellow

    def tick(self, want):  # called once per video second
        if self.yellow_left:
            self.yellow_left -= 1
            if not self.yellow_left:
                self.phase, self.since = self.pending, 0
            return
        self.since += 1
        if want != self.phase and self.since >= self.min_green:
            self.yellow_left, self.pending = self.yellow, want

    def color(self, axis):
        if self.phase == axis:
            return "yellow" if self.yellow_left else "green"
        return "red"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--lanes", help="lanes.json from a previous --draw")
    ap.add_argument("--draw", action="store_true", help="draw lane polygons interactively")
    ap.add_argument("--yolo", action="store_true", help="use YOLOv8 instead of motion detection")
    ap.add_argument("--model", default="models/dqn.pt")
    ap.add_argument("--no-gui", action="store_true", help="no window; write annotated video + CSV only")
    ap.add_argument("--out", default="out")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop after N video seconds (0 = whole video)")
    ap.add_argument("--queue-scale", type=float, default=1.0,
                    help="multiply counted vehicles: camera sees only part of the real queue (try 2-3)")
    ap.add_argument("--warmup", type=int, default=30, help="frames to learn the background (motion backend)")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    ok, first = cap.read()
    if not ok:
        sys.exit("Video has no frames")

    if a.draw:
        lanes = draw_lanes(first)
        json.dump(lanes, open("lanes.json", "w"))
        print("Saved lanes.json")
    elif a.lanes:
        lanes = json.load(open(a.lanes))
    else:
        sys.exit("Provide --draw (interactive) or --lanes lanes.json")
    if not lanes:
        sys.exit("No lanes defined")
    lanes_np = {k: np.array(v, np.int32) for k, v in lanes.items()}

    det = make_detector(prefer_yolo=True) if a.yolo else MotionDetector()
    print("Detector:", type(det).__name__)
    analyzer = LaneAnalyzer(lanes_np)
    rl = RLController(a.model)
    sig = VirtualSignal()
    os.makedirs(a.out, exist_ok=True)
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(os.path.join(a.out, "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    logf = open(os.path.join(a.out, "log.csv"), "w", newline="")
    log = csv.writer(logf)
    log.writerow(["t_s"] + [f"pcu_{n}" for n in APPROACH_NAMES] + ["phase", "state", "rl_wants"])

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ema = {n: 0.0 for n in APPROACH_NAMES}
    want, frame_i, last_sec = 0, 0, -1
    served = {n: 0.0 for n in APPROACH_NAMES}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_i / fps
        if a.max_seconds and t > a.max_seconds:
            break
        dets = det.detect(frame)
        if frame_i < a.warmup and isinstance(det, MotionDetector):
            dets = []  # background model still settling
        res = analyzer.analyze(dets)
        for n in APPROACH_NAMES:
            pcu = res.get(n, {"pcu": 0.0})["pcu"] * a.queue_scale
            ema[n] = 0.9 * ema[n] + 0.1 * pcu  # smooth flicker between frames

        sec = int(t)
        if sec != last_sec:
            last_sec = sec
            if sec % 5 == 0:  # RL decision interval = 5 s (as in training)
                q = [min(ema[n] / 20.0, 2.0) for n in APPROACH_NAMES]
                ph = [1.0, 0.0] if sig.phase == 0 else [0.0, 1.0]
                obs = [q + ph + [min(sig.since / 30.0, 2.0)] + [0.0] * 4 + [float(sig.yellow_left > 0)]]
                want = int(rl.act(None, obs)[0])
            sig.tick(want)
            state = "yellow" if sig.yellow_left else "green"
            log.writerow([sec] + [round(ema[n], 2) for n in APPROACH_NAMES] + [sig.phase, state, want])

        vis = frame.copy()
        for d in dets:
            cv2.rectangle(vis, d.box[:2], d.box[2:], (0, 255, 0), 2)
        for n, poly in lanes_np.items():
            c = COL[sig.color(AXIS[APPROACH_NAMES.index(n)])]
            ov = vis.copy()
            cv2.fillPoly(ov, [poly], c)
            vis = cv2.addWeighted(ov, 0.25, vis, 0.75, 0)
            cv2.polylines(vis, [poly], True, c, 2)
            x, y = poly[:, 0].min(), poly[:, 1].min()
            cv2.putText(vis, f"{n}: {ema[n]:.1f} PCU", (int(x), max(int(y) - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
        banner = f"t={t:5.1f}s  GREEN: {'N/S' if sig.phase == 0 else 'E/W'}{' (yellow)' if sig.yellow_left else ''}" \
                 f"   RL suggests: {'N/S' if want == 0 else 'E/W'}"
        cv2.rectangle(vis, (0, 0), (w, 30), (0, 0, 0), -1)
        cv2.putText(vis, banner, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        writer.write(vis)
        if not a.no_gui:
            cv2.imshow("Adaptive signal - press Q to quit", vis)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        frame_i += 1

    cap.release(); writer.release(); logf.close()
    if not a.no_gui:
        cv2.destroyAllWindows()
    print(f"Done: {frame_i} frames ({frame_i / fps:.0f}s). Output: {a.out}/annotated.mp4 and {a.out}/log.csv")


if __name__ == "__main__":
    main()