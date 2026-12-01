"""Train a candidate on new labeled data, compare it with the current model, promote if better."""
import argparse
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests  # noqa: E402

from app import config  # noqa: E402
from app.data import SCENARIOS, generate_data  # noqa: E402
from app.modeling import (  # noqa: E402
    build_reference,
    evaluate,
    load_model,
    save_model,
    save_reference,
    train_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="concept_drift",
                        help="distribution of the new labeled data (default: concept_drift)")
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED + 200)
    parser.add_argument("--dry-run", action="store_true", help="evaluate only; never promote")
    parser.add_argument("--api-url", default=os.getenv("API_URL", "http://localhost:8000"))
    args = parser.parse_args()

    model_file, reference_file = config.model_path(), config.reference_path()
    if not model_file.exists():
        sys.exit(f"No current model at {model_file}. Run scripts/train.py first.")

    train_df = generate_data(args.samples, args.seed, args.scenario)
    eval_df = generate_data(args.samples, args.seed + 1, args.scenario)  # held-out, same regime

    current = load_model(model_file)
    candidate = train_model(train_df)
    current_metrics = evaluate(current, eval_df)
    candidate_metrics = evaluate(candidate, eval_df)

    print(f"Evaluation on {len(eval_df)} held-out rows ({args.scenario}):")
    print(f"{'metric':<10} {'current':>9} {'candidate':>10}")
    for key in current_metrics:
        print(f"{key:<10} {current_metrics[key]:>9.4f} {candidate_metrics[key]:>10.4f}")

    accepted = (
        candidate_metrics["accuracy"] >= current_metrics["accuracy"] + config.MIN_IMPROVEMENT
        and candidate_metrics["f1"] >= current_metrics["f1"]
    )
    print(f"\nAcceptance rule: accuracy gain >= {config.MIN_IMPROVEMENT} and F1 not worse -> "
          f"{'ACCEPTED' if accepted else 'REJECTED'}")

    if not accepted or args.dry_run:
        print("Active model left unchanged." if not accepted else "Dry run: nothing promoted.")
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    shutil.copy2(model_file, model_file.with_name(f"model.backup-{stamp}.joblib"))
    if reference_file.exists():
        shutil.copy2(reference_file, reference_file.with_name(f"reference.backup-{stamp}.json"))

    save_model(candidate, model_file)
    save_reference(build_reference(train_df, candidate_metrics, args.seed), reference_file)
    print(f"Promoted candidate -> {model_file} (previous version backed up, timestamp {stamp})")

    try:
        requests.post(f"{args.api_url}/reload", timeout=10).raise_for_status()
        print("API reloaded the new model.")
    except requests.RequestException:
        print("Could not reach the API; restart it to load the new model: docker compose restart api")


if __name__ == "__main__":
    main()
