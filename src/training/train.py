from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.applications import Xception
from tensorflow.keras.callbacks import Callback, EarlyStopping
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, GaussianNoise, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

SOURCE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_ROOT))

from common.constants import (
    CLASS_INDICES_NAME,
    COLOR_MODE,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DENSE_UNITS,
    DROPOUT_RATE,
    EARLY_STOPPING_PATIENCE,
    GAUSSIAN_NOISE_STDDEV,
    IMG_SIZE,
    INPUT_SHAPE,
    KERAS_ARTIFACT_NAME,
    NUM_CLASSES,
    RAW_CATEGORIES,
    RESCALE_FACTOR,
    RESIZE_INTERPOLATION,
    SAVED_MODEL_VERSION,
    SEED,
    TRAIN_AUGMENTATION,
    TRAIN_MANIFEST_NAME,
    TRAINING_HISTORY_NAME,
    VALIDATION_MANIFEST_NAME,
)

SERVING_INPUT_NAME = "image"
SERVING_OUTPUT_NAME = "probabilities"


class StdoutMetricLogger(Callback):
    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        logs = logs or {}
        print(
            f"[METRIC] epoch={epoch + 1} "
            f"train_loss={logs['loss']:.6f} train_accuracy={logs['accuracy']:.6f} "
            f"val_loss={logs['val_loss']:.6f} val_accuracy={logs['val_accuracy']:.6f}",
            flush=True,
        )


class BestModelCheckpoint(Callback):
    def __init__(self, filepath: Path, monitor: str = "val_loss") -> None:
        super().__init__()
        self.filepath = filepath
        self.monitor = monitor
        self.best = np.inf

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        current = (logs or {}).get(self.monitor)
        if current is None or current >= self.best:
            return
        print(
            f"Epoch {epoch + 1}: {self.monitor} improved from {self.best:.5f} to {current:.5f}, "
            f"saving model to {self.filepath}",
            flush=True,
        )
        self.best = current
        self.model.save(str(self.filepath))


def set_global_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def read_manifest(channel_dir: Path, manifest_name: str, max_images_per_class: int | None) -> pd.DataFrame:
    manifest = pd.read_csv(channel_dir / manifest_name)
    if max_images_per_class is not None:
        manifest = manifest.groupby("label", group_keys=False).head(max_images_per_class)
    return manifest.reset_index(drop=True)


def build_generators(
    train_dir: Path,
    validation_dir: Path,
    batch_size: int,
    max_images_per_class: int | None,
):
    common_flow_args = {
        "x_col": "relative_path",
        "y_col": "label",
        "classes": list(RAW_CATEGORIES),
        "target_size": IMG_SIZE,
        "color_mode": COLOR_MODE,
        "class_mode": "sparse",
        "interpolation": RESIZE_INTERPOLATION,
        "batch_size": batch_size,
        "validate_filenames": False,
    }
    train_generator = ImageDataGenerator(rescale=RESCALE_FACTOR, **TRAIN_AUGMENTATION).flow_from_dataframe(
        read_manifest(train_dir, TRAIN_MANIFEST_NAME, max_images_per_class),
        directory=str(train_dir),
        shuffle=True,
        seed=SEED,
        **common_flow_args,
    )
    validation_generator = ImageDataGenerator(rescale=RESCALE_FACTOR).flow_from_dataframe(
        read_manifest(validation_dir, VALIDATION_MANIFEST_NAME, max_images_per_class),
        directory=str(validation_dir),
        shuffle=False,
        **common_flow_args,
    )
    expected_indices = {category: index for index, category in enumerate(RAW_CATEGORIES)}
    if train_generator.class_indices != expected_indices:
        raise RuntimeError(f"class_indices inesperado: {train_generator.class_indices}")
    return train_generator, validation_generator


def build_model() -> Sequential:
    base_model = Xception(weights="imagenet", input_shape=INPUT_SHAPE, include_top=False)
    for layer in base_model.layers:
        layer.trainable = False
    model = Sequential(
        [
            base_model,
            GaussianNoise(GAUSSIAN_NOISE_STDDEV),
            GlobalAveragePooling2D(),
            Dense(DENSE_UNITS, activation="relu"),
            BatchNormalization(),
            GaussianNoise(GAUSSIAN_NOISE_STDDEV),
            Dropout(DROPOUT_RATE),
            Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="Xception_Cervical_Classifier",
    )
    return model


def export_saved_model(model: tf.keras.Model, export_dir: Path) -> None:
    @tf.function(input_signature=[tf.TensorSpec([None, *INPUT_SHAPE], tf.float32, name=SERVING_INPUT_NAME)])
    def serve(image):
        return {SERVING_OUTPUT_NAME: model(image, training=False)}

    tf.saved_model.save(model, str(export_dir), signatures={"serving_default": serve})


def copy_serving_code(model_dir: Path, source_root: Path = SOURCE_ROOT) -> None:
    code_dir = model_dir / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_root / "inference" / "inference.py", code_dir / "inference.py")
    shutil.copy2(source_root / "inference" / "requirements.txt", code_dir / "requirements.txt")
    shutil.copytree(
        source_root / "common",
        code_dir / "common",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def train(args: argparse.Namespace) -> dict:
    set_global_seed()
    model_dir = Path(args.model_dir)
    output_data_dir = Path(args.output_data_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    output_data_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / KERAS_ARTIFACT_NAME

    train_generator, validation_generator = build_generators(
        Path(args.train_dir), Path(args.validation_dir), args.batch_size, args.max_images_per_class
    )
    model = build_model()
    model.compile(
        optimizer=Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=args.epochs,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True, verbose=1),
            BestModelCheckpoint(checkpoint_path, monitor="val_loss"),
            StdoutMetricLogger(),
        ],
        verbose=2,
    )

    best_model = tf.keras.models.load_model(str(checkpoint_path))
    export_saved_model(best_model, model_dir / SAVED_MODEL_VERSION)
    (model_dir / CLASS_INDICES_NAME).write_text(json.dumps(train_generator.class_indices, indent=2))
    copy_serving_code(model_dir)

    history_payload = {
        "epochs_run": len(history.history["loss"]),
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "best_val_loss": float(np.min(history.history["val_loss"])),
        "history": {key: [float(value) for value in values] for key, values in history.history.items()},
    }
    (output_data_dir / TRAINING_HISTORY_NAME).write_text(json.dumps(history_payload, indent=2))
    print(json.dumps({key: history_payload[key] for key in ("epochs_run", "best_epoch", "best_val_loss")}), flush=True)
    return history_payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--max-images-per-class", type=int, default=None)
    parser.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    parser.add_argument(
        "--validation-dir", default=os.environ.get("SM_CHANNEL_VALIDATION", "/opt/ml/input/data/validation")
    )
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    parser.add_argument("--output-data-dir", default=os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data"))
    known, _ = parser.parse_known_args(argv)
    return known


if __name__ == "__main__":
    train(parse_args())
