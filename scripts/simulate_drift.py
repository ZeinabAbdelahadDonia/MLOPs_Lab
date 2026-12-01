"""Send a drifted batch to the running API and print the drift / performance report.

The batch is posted to /monitor/batch, so the Prometheus gauges inside the API
(model_drift_detected, model_observed_accuracy, ...) are updated and Prometheus scrapes them.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests  # noqa: E402

from app.config import FEATURE_NAMES, RANDOM_SEED, TARGET  # noqa: E402
from app.data import generate_data  # noqa: E402

MODES = {"data": "data_drift", "concept": "concept_drift"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED + 100)
    parser.add_argument("--api-url", default=os.getenv("API_URL", "http://localhost:8000"))
    args = parser.parse_args()

    df = generate_data(args.samples, args.seed, MODES[args.mode])
    records = [
        {"features": row[FEATURE_NAMES].to_dict(), "label": int(row[TARGET])}
        for _, row in df.iterrows()
    ]

    try:
        resp = requests.post(f"{args.api_url}/monitor/batch", json={"records": records}, timeout=60)
    except requests.ConnectionError:
        sys.exit(f"Could not reach the API at {args.api_url}. Is it running? (docker compose ps)")
    if resp.status_code != 200:
        sys.exit(f"API returned {resp.status_code}: {resp.text}")
    result = resp.json()

    print(f"Scenario: {MODES[args.mode]}  ({result['n_records']} records)\n")
    print(f"{'feature':<12} {'PSI':>8} {'KS stat':>9} {'KS p-value':>12}  drifted")
    for name, r in result["drift"]["features"].items():
        print(f"{name:<12} {r['psi']:>8.3f} {r['ks_statistic']:>9.3f} {r['ks_pvalue']:>12.2e}  {r['drifted']}")
    print(f"\nData drift detected:  {result['drift']['drift_detected']}"
          f"  ({len(result['drift']['drifted_features'])}/{len(FEATURE_NAMES)} features)")
    print(f"Baseline accuracy:    {result['baseline_accuracy']}")
    print(f"Observed accuracy:    {result['observed_accuracy']}")
    print(f"Retrain recommended:  {result['retrain_recommended']}")
    for reason in result["reasons"]:
        print(f"  - {reason}")
    print("\nCheck the gauges in Prometheus (http://localhost:9090), e.g. model_drift_detected.")


if __name__ == "__main__":
    main()
