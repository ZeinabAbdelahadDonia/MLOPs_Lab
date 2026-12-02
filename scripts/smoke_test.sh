#!/usr/bin/env bash
# End-to-end check used by GitHub Actions (also runnable locally on Linux/macOS/WSL):
# build -> start -> train -> reload -> predict -> drift -> verify Prometheus scrapes the API.
set -euo pipefail

API=http://localhost:8000
PROM=http://localhost:9090

cleanup() { docker compose down -v >/dev/null 2>&1 || true; }
fail() { echo "SMOKE TEST FAILED: $1"; docker compose logs --no-color | tail -n 80; exit 1; }
trap cleanup EXIT

docker compose up --build -d --wait --wait-timeout 120 || fail "services did not become healthy"

docker compose exec -T api python scripts/train.py
curl -fsS -X POST "$API/reload" | grep -q '"model_loaded":true' || fail "model did not load"

curl -fsS -X POST "$API/predict" -H 'Content-Type: application/json' \
  -d '{"features":{"feature_0":0.2,"feature_1":-1.1,"feature_2":0.5,"feature_3":1.2,"feature_4":-0.4,"feature_5":0.7}}' \
  | grep -q predicted_class || fail "prediction failed"

docker compose exec -T api python scripts/simulate_drift.py --mode data
docker compose exec -T api python scripts/simulate_drift.py --mode concept

curl -fsS "$API/metrics" | grep -q '^prediction_requests_total' || fail "API metrics missing"

for _ in $(seq 1 20); do
  if curl -fsS "$PROM/api/v1/query?query=model_drift_detected" | grep -q '"result":\[{'; then
    echo "Prometheus is scraping the API. Smoke test passed."
    exit 0
  fi
  sleep 3
done
fail "Prometheus never returned model_drift_detected"
