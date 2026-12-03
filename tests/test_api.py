import time
import pytest
pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from server.app import app, runner

c = TestClient(app)


def test_state_and_health():
    assert c.get("/api/health").json()["ok"]
    s = c.get("/api/state").json()
    assert len(s["nodes"]) == 4 and "kpi" in s


def test_override_emergency_and_validation():
    assert c.post("/api/override", json={"node": 0, "phase": 1, "duration_s": 30}).status_code == 200
    assert c.post("/api/override", json={"node": 99, "phase": 1}).status_code == 404
    assert c.post("/api/override", json={"node": 0, "phase": 5}).status_code == 422
    assert c.post("/api/emergency", json={"node": 1, "approach": "N"}).status_code == 200
    assert c.post("/api/emergency", json={"node": 1, "approach": "Z"}).status_code == 422
    assert c.delete("/api/override/0").status_code == 200


def test_controller_switch_and_timings():
    assert c.post("/api/controller", json={"mode": "fixed"}).json()["mode"] == "fixed"
    assert c.post("/api/controller", json={"mode": "nope"}).status_code == 400
    t = c.get("/api/signal-timings/2").json()
    assert t["plan"]["phases"][0]["movements"] == ["N", "S"]
    assert c.get("/api/signal-timings/42").status_code == 404
    c.post("/api/controller", json={"mode": runner.mode})
