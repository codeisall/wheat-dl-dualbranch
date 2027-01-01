
from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    pm, rm, fm, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(pm),
        "macro_recall": float(rm),
        "macro_f1": float(fm),
        "weighted_precision": float(pw),
        "weighted_recall": float(rw),
        "weighted_f1": float(fw),
    }


def compute_per_class_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]
) -> Dict[str, Dict[str, float]]:
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    out: Dict[str, Dict[str, float]] = {}
    for idx, name in enumerate(class_names):
        out[str(name)] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1_score": float(f1[idx]),
            "support": int(sup[idx]),
        }
    return out


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    rng = np.random.RandomState(seed)
    idx_by_class = [np.where(y_true == c)[0] for c in np.unique(y_true)]
    accs, f1s, bals = [], [], []
    for _ in range(n_boot):
        sample_idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in idx_by_class])
        yt, yp = y_true[sample_idx], y_pred[sample_idx]
        accs.append(accuracy_score(yt, yp))
        bals.append(balanced_accuracy_score(yt, yp))
        _, _, fm, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
        f1s.append(fm)
    return {
        "acc_ci_lo": float(np.percentile(accs, 2.5)),
        "acc_ci_hi": float(np.percentile(accs, 97.5)),
        "macro_f1_ci_lo": float(np.percentile(f1s, 2.5)),
        "macro_f1_ci_hi": float(np.percentile(f1s, 97.5)),
        "bal_acc_ci_lo": float(np.percentile(bals, 2.5)),
        "bal_acc_ci_hi": float(np.percentile(bals, 97.5)),
    }
