"""Small, dependency-light metrics helpers shared by evaluation scripts."""
from __future__ import annotations

from typing import Iterable, List, Dict


def classification_metrics(labels: Iterable[int], predictions: Iterable[int]) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, recall_score

    y_true = list(labels)
    y_pred = list(predictions)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "negative_recall": float(recall_score(y_true, y_pred, pos_label=0)),
    }


def threshold_predictions(negative_probabilities: Iterable[float], threshold: float) -> List[int]:
    """Return 0 when P(negative) >= threshold, otherwise 1."""
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")
    return [0 if float(p) >= threshold else 1 for p in negative_probabilities]
