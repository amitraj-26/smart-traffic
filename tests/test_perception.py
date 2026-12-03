import numpy as np
import cv2
from traffic_ai.perception import MotionDetector, LaneAnalyzer, to_rl_queue


def frame_with(boxes, size=(240, 320)):
    f = np.full((*size, 3), 90, np.uint8)
    for (x, y, w, h) in boxes:
        cv2.rectangle(f, (x, y), (x + w, y + h), (230, 230, 230), -1)
    return f


def test_counts_vehicles_in_lane_polygons():
    det = MotionDetector()
    for _ in range(40):  # learn empty background
        det.detect(frame_with([]))
    # two cars in the north lane (left), one bus in the east lane (right)
    dets = det.detect(frame_with([(40, 30, 40, 40), (40, 100, 40, 40), (200, 150, 70, 60)]))
    lanes = {"N": np.array([[20, 0], [120, 0], [120, 240], [20, 240]]),
             "E": np.array([[180, 0], [310, 0], [310, 240], [180, 240]])}
    res = LaneAnalyzer(lanes).analyze(dets)
    assert res["N"]["count"] == 2
    assert res["E"]["count"] == 1 and res["E"]["by_class"]["bus"] == 1
    q = to_rl_queue({**res, "S": {"pcu": 0}, "W": {"pcu": 0}})
    assert q[0] > 0 and q[2] > q[1]
