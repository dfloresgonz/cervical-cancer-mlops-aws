import numpy as np
import pytest

pytest.importorskip("sklearn")

from training.evaluate import build_evaluation_report

NOTEBOOK_CONFUSION_MATRIX = np.array(
    [
        [77, 1, 2, 1, 1],
        [5, 56, 13, 3, 5],
        [0, 2, 73, 5, 0],
        [1, 3, 1, 72, 1],
        [0, 0, 0, 0, 83],
    ]
)


def _labels_from_confusion_matrix(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true, y_pred = [], []
    for true_index, row in enumerate(matrix):
        for pred_index, count in enumerate(row):
            y_true.extend([true_index] * int(count))
            y_pred.extend([pred_index] * int(count))
    return np.array(y_true), np.array(y_pred)


def test_report_reproduces_notebook_baseline():
    report = build_evaluation_report(*_labels_from_confusion_matrix(NOTEBOOK_CONFUSION_MATRIX))
    metrics = report["classification_metrics"]
    assert metrics["accuracy"]["value"] == 0.8914
    assert metrics["macro_f1"]["value"] == 0.888
    assert metrics["weighted_f1"]["value"] == 0.8882
    assert metrics["per_class"]["Dyskeratotic"] == {
        "precision": 0.9277,
        "recall": 0.939,
        "f1_score": 0.9333,
        "support": 82,
    }
    assert metrics["per_class"]["Koilocytotic"]["recall"] == 0.6829
    assert metrics["per_class"]["Superficial-Intermediate"]["recall"] == 1.0
    assert [value["support"] for value in metrics["per_class"].values()] == [82, 82, 80, 78, 83]
    assert report["clinical_safety_gates"] == {
        "dyskeratotic_recall": 0.939,
        "koilocytotic_recall": 0.6829,
        "abnormal_to_normal_false_negatives": 10,
    }
    assert report["confusion_matrix"]["matrix"] == NOTEBOOK_CONFUSION_MATRIX.tolist()


def test_report_handles_missing_class_predictions():
    report = build_evaluation_report(np.array([0, 1, 2, 3, 4]), np.array([0, 0, 0, 0, 0]))
    assert report["classification_metrics"]["per_class"]["Koilocytotic"]["precision"] == 0.0
    assert len(report["confusion_matrix"]["matrix"]) == 5
