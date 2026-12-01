"""Synthetic data generation for the baseline, data-drift and concept-drift scenarios."""
import numpy as np
import pandas as pd

from app.config import FEATURE_NAMES, TARGET

# The "true" relationship between features and the label.
BASELINE_WEIGHTS = np.array([1.5, -1.0, 0.8, 0.5, -0.7, 0.3])
# Concept drift: the same inputs now relate to the label differently.
CONCEPT_WEIGHTS = np.array([-1.5, 1.0, 0.8, 0.5, 0.7, 0.3])

SCENARIOS = ("baseline", "data_drift", "concept_drift")


def generate_data(n_samples: int, seed: int, scenario: str = "baseline") -> pd.DataFrame:
    """Return a labeled DataFrame.

    baseline       - reference distribution and reference label rule.
    data_drift     - features are shifted/rescaled (P(X) changes); label rule unchanged.
    concept_drift  - features look like baseline; label rule changes (P(y|X) changes).
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; choose from {SCENARIOS}")

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, len(FEATURE_NAMES)))
    weights = BASELINE_WEIGHTS

    if scenario == "data_drift":
        X[:, 0] += 1.5   # mean shift
        X[:, 1] *= 1.8   # variance change
        X[:, 2] -= 1.0   # mean shift
    elif scenario == "concept_drift":
        weights = CONCEPT_WEIGHTS

    logits = X @ weights + rng.normal(scale=0.5, size=n_samples)
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df[TARGET] = (logits > 0).astype(int)
    return df
