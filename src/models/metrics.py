import json
from pathlib import Path
from typing import Dict

from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def classification_metrics(y_true, y_pred, y_proba) -> Dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
    }


def save_metrics(metrics: Dict[str, float], path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
