from pytest import approx

from src.models.metrics import classification_metrics


def test_classification_metrics():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 0, 1]
    y_proba = [0.1, 0.6, 0.4, 0.9]

    metrics = classification_metrics(y_true, y_pred, y_proba)

    assert metrics["precision"] == approx(0.5)
    assert metrics["recall"] == approx(0.5)
    assert metrics["f1"] == approx(0.5)
    assert metrics["roc_auc"] == approx(0.75)
