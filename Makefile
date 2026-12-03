.PHONY: train evaluate serve test all
train:    ; python -m traffic_ai.rl --episodes 300 --out models/dqn.pt && python -m traffic_ai.forecast && python -c "from traffic_ai.anomaly import IncidentDetector as I; I.train()"
evaluate: ; python -m traffic_ai.evaluate
serve:    ; python -m uvicorn server.app:app --port 8000
test:     ; python -m pytest -q tests
all: train evaluate test
