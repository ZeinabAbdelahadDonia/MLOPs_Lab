"""Train the baseline model and write artifacts/model.joblib and artifacts/reference.json."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.model_selection import train_test_split  # noqa: E402

from app import config  # noqa: E402
from app.data import generate_data  # noqa: E402
from app.modeling import build_reference, evaluate, save_model, save_reference, train_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    df = generate_data(args.samples, args.seed, "baseline")
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=args.seed, stratify=df[config.TARGET]
    )

    model = train_model(train_df)
    metrics = evaluate(model, test_df)
    print("Test metrics:")
    print(json.dumps(metrics, indent=2))

    save_model(model, config.model_path())
    save_reference(build_reference(train_df, metrics, args.seed), config.reference_path())
    print(f"Saved model     -> {config.model_path()}")
    print(f"Saved reference -> {config.reference_path()}")
    print("Next: POST /reload (or restart the api container) so the service loads the new model.")


if __name__ == "__main__":
    main()
