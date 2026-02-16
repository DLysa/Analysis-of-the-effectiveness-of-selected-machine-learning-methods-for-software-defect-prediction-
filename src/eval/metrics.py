from typing import Dict, Any, Optional
import numpy as np
from sklearn.metrics import (
    average_precision_score, roc_auc_score, f1_score, precision_score, recall_score,
    brier_score_loss, matthews_corrcoef, accuracy_score, confusion_matrix
)

def precision_at_k(y_true: np.ndarray, y_scores: np.ndarray, k_ratio: float = 0.2) -> float:
    """Oblicza Precision w top K% próbek (domyślnie 20%)."""
    n = len(y_true)
    k = max(1, int(n * k_ratio))
    idx = np.argsort(-y_scores)[:k]
    return float((y_true[idx] == 1).mean())

def compute_all_metrics(
        y_true: np.ndarray,
        y_scores: np.ndarray,
        threshold: Optional[float] = 0.5,
        return_cm: bool = False
) -> Dict[str, Any]:
    """Agreguje kluczowe metryki klasyfikacji binarnej."""
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)

    # obsługa wyjścia z predict_proba (N, 2)
    if y_scores.ndim == 2 and y_scores.shape[1] == 2:
        y_scores = y_scores[:, 1]

    y_pred = (y_scores >= threshold).astype(int)
    out = {}

    # metryki progowe i probabilistyczne
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, y_scores))
    except Exception:
        out["roc_auc"] = np.nan

    try:
        out["auc_pr"] = float(average_precision_score(y_true, y_scores))
    except Exception:
        out["auc_pr"] = np.nan

    try:
        out["accuracy"] = float(accuracy_score(y_true, y_pred))
    except Exception:
        out["accuracy"] = np.nan

    out["f1_pos"] = float(f1_score(y_true, y_pred, zero_division=0))
    out["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    out["recall"] = float(recall_score(y_true, y_pred, zero_division=0))

    try:
        out["p_at_20"] = float(precision_at_k(y_true, y_scores, 0.2))
    except Exception:
        out["p_at_20"] = np.nan

    try:
        out["mcc"] = float(matthews_corrcoef(y_true, y_pred))
    except Exception:
        out["mcc"] = np.nan

    try:
        out["brier"] = float(brier_score_loss(y_true, y_scores))
    except Exception:
        out["brier"] = np.nan

    if return_cm:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        out["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

    return out