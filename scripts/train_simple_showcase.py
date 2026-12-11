"""Export train-only raw OLS artifacts for the React showcase.

Run from the repository root: .venv/bin/python scripts/train_simple_showcase.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.service import SIMPLE_FEATURES, TARGET, training


def main():
    # Verify the training split before fitting; never read validation or test.
    training()
    rows = pd.read_csv(ROOT / "data/train/dataset.csv")
    output = ROOT / "outputs/simple/models"
    output.mkdir(parents=True, exist_ok=True)
    for variant, feature in SIMPLE_FEATURES.items():
        estimator = LinearRegression().fit(rows[[feature]], rows[TARGET])
        joblib.dump({
            "model_id": variant, "feature": feature, "estimator": estimator,
            "clipping": False, "prediction_policy": "raw_ols",
            "fit_split": "train", "n_fit": len(rows),
        }, output / f"{variant}_train_only.joblib")


if __name__ == "__main__":
    main()
