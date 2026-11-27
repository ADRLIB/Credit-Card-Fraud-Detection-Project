"""Score new transactions with a trained model.

Example:
    python -m src.predict --input data/new_transactions.csv --output reports/predictions.csv
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.config import DEFAULT_MODEL_PATH


def load_model(path=DEFAULT_MODEL_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run `python -m src.train` first.")
    return joblib.load(path)


def predict(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Return a copy of df with fraud_probability and is_fraud columns added."""
    missing = [c for c in artifact["features"] if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing columns: {missing}")

    proba = artifact["pipeline"].predict_proba(df[artifact["features"]])[:, 1]
    out = df.copy()
    out["fraud_probability"] = proba.round(4)
    out["is_fraud"] = (proba >= artifact["threshold"]).astype(int)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="CSV of transactions to score")
    parser.add_argument("--output", default="reports/predictions.csv")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    args = parser.parse_args(argv)

    artifact = load_model(args.model)
    result = predict(pd.read_csv(args.input), artifact)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Scored {len(result):,} transactions; flagged {int(result['is_fraud'].sum()):,} as fraud -> {args.output}")


if __name__ == "__main__":
    main()
