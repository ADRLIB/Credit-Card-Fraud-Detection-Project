"""Train, tune and evaluate a fraud model, then save it.

Examples:
    python -m src.train                                   # gradient boosting on data/creditcard.csv
    python -m src.train --model logreg
    python -m src.train --compare                         # train all models and compare
    python -m src.train --data data/sample_creditcard.csv # use the synthetic sample
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH, FEATURES, REPORTS_DIR
from src.data import load_data, split_data
from src.evaluate import compute_metrics, find_best_threshold
from src.models import MODELS, build_pipeline


def train_and_evaluate(model_name: str, splits) -> tuple[object, float, dict]:
    X_train, X_val, X_test, y_train, y_val, y_test = splits

    pipeline = build_pipeline(model_name)
    pipeline.fit(X_train, y_train)

    # 1. Choose the decision threshold on validation data.
    threshold = find_best_threshold(y_val, pipeline.predict_proba(X_val)[:, 1])

    # 2. Report final performance on test data the model has never seen.
    test_proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, test_proba, threshold)
    return pipeline, threshold, metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to the transactions CSV")
    parser.add_argument("--model", default="gradient_boosting", choices=list(MODELS))
    parser.add_argument("--compare", action="store_true", help="Train every model and keep the best by PR-AUC")
    parser.add_argument("--out", default=DEFAULT_MODEL_PATH, help="Where to save the trained model")
    args = parser.parse_args(argv)

    df = load_data(args.data)
    print(f"Loaded {len(df):,} transactions, {int(df['Class'].sum()):,} fraud ({df['Class'].mean():.3%})")
    splits = split_data(df)

    model_names = list(MODELS) if args.compare else [args.model]
    results = {}
    for name in model_names:
        print(f"\nTraining {name}...")
        pipeline, threshold, metrics = train_and_evaluate(name, splits)
        results[name] = (pipeline, threshold, metrics)
        print(json.dumps(metrics, indent=2))

    if args.compare:
        table = pd.DataFrame({n: r[2] for n, r in results.items()}).T
        print("\nModel comparison (test set):")
        print(table[["pr_auc", "roc_auc", "precision", "recall", "f1", "threshold"]].sort_values("pr_auc", ascending=False))

    best_name = max(results, key=lambda n: results[n][2]["pr_auc"])
    pipeline, threshold, metrics = results[best_name]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "threshold": threshold, "features": FEATURES, "model_name": best_name}, out)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps({n: r[2] for n, r in results.items()}, indent=2))

    print(f"\nSaved {best_name} to {out} (threshold {threshold:.3f}). Metrics in {REPORTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
