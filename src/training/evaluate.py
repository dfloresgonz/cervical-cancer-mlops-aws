from __future__ import annotations

import argparse
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.constants import (
    CLEAN_CLASS_NAMES,
    COLOR_MODE,
    DEFAULT_BATCH_SIZE,
    EVALUATION_REPORT_NAME,
    HIGH_RISK_CLASSES,
    IMG_SIZE,
    NORMAL_CLASSES,
    NUM_CLASSES,
    RAW_CATEGORIES,
    RESCALE_FACTOR,
    RESIZE_INTERPOLATION,
    SAVED_MODEL_VERSION,
    TEST_MANIFEST_NAME,
)

SERVING_INPUT_NAME = "image"
SERVING_OUTPUT_NAME = "probabilities"


def build_evaluation_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(range(NUM_CLASSES))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = {
        name: {
            "precision": round(float(precision[index]), 4),
            "recall": round(float(recall[index]), 4),
            "f1_score": round(float(f1[index]), 4),
            "support": int(support[index]),
        }
        for index, name in enumerate(CLEAN_CLASS_NAMES)
    }
    abnormal_rows = [CLEAN_CLASS_NAMES.index(name) for name in HIGH_RISK_CLASSES]
    normal_columns = [CLEAN_CLASS_NAMES.index(name) for name in NORMAL_CLASSES]
    return {
        "classification_metrics": {
            "accuracy": {"value": round(float(accuracy_score(y_true, y_pred)), 4)},
            "macro_f1": {"value": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4)},
            "weighted_f1": {
                "value": round(float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4)
            },
            "per_class": per_class,
        },
        "clinical_safety_gates": {
            "dyskeratotic_recall": per_class["Dyskeratotic"]["recall"],
            "koilocytotic_recall": per_class["Koilocytotic"]["recall"],
            "abnormal_to_normal_false_negatives": int(matrix[np.ix_(abnormal_rows, normal_columns)].sum()),
        },
        "confusion_matrix": {"labels": list(CLEAN_CLASS_NAMES), "matrix": matrix.tolist()},
    }


def extract_model(model_path: Path, target_dir: Path) -> Path:
    if model_path.is_dir():
        return model_path
    with tarfile.open(model_path) as archive:
        archive.extractall(target_dir)
    return target_dir


def predict_test_set(model_root: Path, test_dir: Path, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    serving_fn = tf.saved_model.load(str(model_root / SAVED_MODEL_VERSION)).signatures["serving_default"]
    generator = ImageDataGenerator(rescale=RESCALE_FACTOR).flow_from_dataframe(
        pd.read_csv(test_dir / TEST_MANIFEST_NAME),
        directory=str(test_dir),
        x_col="relative_path",
        y_col="label",
        classes=list(RAW_CATEGORIES),
        target_size=IMG_SIZE,
        color_mode=COLOR_MODE,
        class_mode="sparse",
        interpolation=RESIZE_INTERPOLATION,
        batch_size=batch_size,
        shuffle=False,
        validate_filenames=False,
    )
    probabilities = [
        serving_fn(**{SERVING_INPUT_NAME: tf.constant(generator[index][0], dtype=tf.float32)})[SERVING_OUTPUT_NAME].numpy()
        for index in range(len(generator))
    ]
    return np.asarray(generator.classes), np.concatenate(probabilities)


def run(model_path: Path, test_dir: Path, output_dir: Path, batch_size: int) -> dict:
    with tempfile.TemporaryDirectory() as workdir:
        model_root = extract_model(model_path, Path(workdir))
        y_true, probabilities = predict_test_set(model_root, test_dir, batch_size)
    report = build_evaluation_report(y_true, probabilities.argmax(axis=1))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / EVALUATION_REPORT_NAME).write_text(json.dumps(report, indent=2))
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=Path("/opt/ml/processing/model/model.tar.gz"))
    parser.add_argument("--test-dir", type=Path, default=Path("/opt/ml/processing/test"))
    parser.add_argument("--output-dir", type=Path, default=Path("/opt/ml/processing/evaluation"))
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = run(args.model_path, args.test_dir, args.output_dir, args.batch_size)
    print(json.dumps(report["classification_metrics"]["accuracy"]), flush=True)
    print(json.dumps(report["clinical_safety_gates"]), flush=True)


if __name__ == "__main__":
    main()
