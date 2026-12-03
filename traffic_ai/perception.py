"""Traffic perception: vehicle detection, classification and per-lane queue/flow.

Two interchangeable backends behind one interface:

* ``YoloDetector``   - YOLOv8 (``pip install ultralytics``), classes car/bus/truck/motorcycle.
* ``MotionDetector`` - OpenCV MOG2 background subtraction. No weights, runs on a
  Raspberry-Pi/Jetson-class edge box; classifies by blob size.

``LaneAnalyzer`` counts detections inside user-defined lane polygons (one per
approach) and converts them to queue length / occupancy for the RL state.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

CLASS_MAP = {"motorcycle": "2W", "bicycle": "2W", "car": "car", "bus": "bus", "truck": "bus"}


@dataclass
class Detection:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    cls: str
    conf: float = 1.0

    @property
    def center(self):
        return ((self.box[0] + self.box[2]) // 2, (self.box[1] + self.box[3]) // 2)


class MotionDetector:
    """Edge-friendly detector: MOG2 + morphology + size-based classification."""

    def __init__(self, min_area=150, history=500, var_threshold=32, learning_rate=0.002):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold, detectShadows=False)
        self.min_area, self.lr = min_area, learning_rate
        self.k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _classify(self, area):
        if area < 500:
            return "2W"
        return "car" if area < 2500 else "bus"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        fg = self.bg.apply(frame, learningRate=self.lr)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k, iterations=2)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cnts:
            a = cv2.contourArea(c)
            if a >= self.min_area:
                x, y, w, h = cv2.boundingRect(c)
                out.append(Detection((x, y, x + w, y + h), self._classify(a)))
        return out


class YoloDetector:
    def __init__(self, weights="yolov8n.pt", conf=0.35, device="cpu"):
        from ultralytics import YOLO  # optional dependency

        self.model = YOLO(weights)
        self.conf, self.device = conf, device

    def detect(self, frame: np.ndarray) -> list[Detection]:
        res = self.model.predict(frame, conf=self.conf, device=self.device, verbose=False)[0]
        out = []
        for b in res.boxes:
            name = res.names[int(b.cls)]
            if name in CLASS_MAP:
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                out.append(Detection((x1, y1, x2, y2), CLASS_MAP[name], float(b.conf)))
        return out


def make_detector(prefer_yolo=True, **kw):
    if prefer_yolo:
        try:
            return YoloDetector(**kw)
        except Exception:  # ultralytics missing / weights unavailable offline
            pass
    return MotionDetector()


@dataclass
class LaneAnalyzer:
    """Counts detections per lane polygon; one polygon per intersection approach."""

    lanes: dict[str, np.ndarray]  # name -> Nx2 int polygon
    veh_length_px: float = 40.0  # image-space vehicle pitch used to turn area -> queue
    _prev: dict = field(default_factory=dict)

    def analyze(self, detections: list[Detection]) -> dict:
        out = {}
        for name, poly in self.lanes.items():
            cnt = {"car": 0, "bus": 0, "2W": 0}
            for d in detections:
                if cv2.pointPolygonTest(poly.astype(np.float32), d.center, False) >= 0:
                    cnt[d.cls] += 1
            total = sum(cnt.values())
            # passenger-car-unit weighting: bus 2.5, 2W 0.4
            pcu = cnt["car"] + 2.5 * cnt["bus"] + 0.4 * cnt["2W"]
            out[name] = {"count": total, "by_class": cnt, "pcu": round(pcu, 2)}
        return out

    @staticmethod
    def draw(frame, detections, lanes):
        vis = frame.copy()
        for name, poly in lanes.items():
            cv2.polylines(vis, [poly.astype(np.int32)], True, (0, 200, 255), 2)
        for d in detections:
            cv2.rectangle(vis, d.box[:2], d.box[2:], (0, 255, 0), 2)
            cv2.putText(vis, d.cls, (d.box[0], d.box[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return vis


def to_rl_queue(analysis: dict, cap: float = 20.0) -> list[float]:
    """Map lane analysis (order N,S,E,W) -> normalised queue features used by the RL state."""
    return [min(analysis.get(a, {"pcu": 0})["pcu"] / cap, 2.0) for a in ("N", "S", "E", "W")]
