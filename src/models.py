"""Model definitions.

Every model is wrapped in a scikit-learn Pipeline so preprocessing (scaling) is learned
from the training data only and applied the same way at prediction time.
"""

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE


def _logistic_regression():
    # Simple, fast, interpretable baseline. class_weight="balanced" makes each fraud case
    # count much more than a normal one, which counters the class imbalance.
    return LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)


def _random_forest():
    return RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def _gradient_boosting():
    # Usually the strongest of the three on tabular data like this.
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.1,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


MODELS = {
    "logreg": _logistic_regression,
    "random_forest": _random_forest,
    "gradient_boosting": _gradient_boosting,
}


def build_pipeline(model_name: str) -> Pipeline:
    if model_name not in MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(MODELS)}")
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", MODELS[model_name]()),
    ])
