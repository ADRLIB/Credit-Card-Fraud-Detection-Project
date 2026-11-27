"""Metrics and threshold selection.

Why not accuracy? Only ~0.17% of transactions are fraud, so a model that says
"never fraud" is 99.83% accurate and completely useless. We use instead:

- Precision: of the transactions we flagged, how many were really fraud?
- Recall:    of all the real frauds, how many did we catch?
- PR-AUC (average precision): precision/recall trade-off across all thresholds.
  The best single number for heavily imbalanced problems.
- ROC-AUC: common, but looks optimistic when positives are this rare.
"""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_best_threshold(y_true, y_proba) -> float:
    """Pick the probability cut-off that maximizes F1 (balance of precision and recall).

    Models output a fraud probability; the default 0.5 cut-off is rarely the best one
    when classes are imbalanced. Call this on the *validation* set, never the test set.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # precision/recall have one more entry than thresholds; drop the last point.
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    return float(thresholds[np.argmax(f1)])


def compute_metrics(y_true, y_proba, threshold: float) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "pr_auc": round(average_precision_score(y_true, y_proba), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
        "true_negatives": int(tn),
        "false_positives": int(fp),  # legit transactions wrongly blocked
        "false_negatives": int(fn),  # frauds we missed
        "true_positives": int(tp),
    }
