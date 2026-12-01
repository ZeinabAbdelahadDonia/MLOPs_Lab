"""Central configuration. Paths can be overridden with environment variables."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURE_NAMES = [f"feature_{i}" for i in range(6)]
TARGET = "target"
RANDOM_SEED = 42

# Drift / retraining rules (teaching defaults).
PSI_THRESHOLD = 0.2            # PSI >= 0.2 is a commonly used "significant shift" rule of thumb
KS_PVALUE_THRESHOLD = 0.01     # a feature is "drifted" only if PSI and KS agree
DRIFTED_FEATURE_SHARE = 0.5    # recommend retraining if at least half the features drifted
ACCURACY_DROP_THRESHOLD = 0.05 # ...or if observed accuracy falls this far below baseline
MIN_IMPROVEMENT = 0.02         # candidate must beat the current model by this much accuracy


def model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "artifacts" / "model.joblib"))


def reference_path() -> Path:
    return Path(os.getenv("REFERENCE_PATH", model_path().with_name("reference.json")))
