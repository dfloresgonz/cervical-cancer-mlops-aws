from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.constants import (
    FEEDBACK_FILE_PREFIX,
    RAW_CATEGORIES,
    SEED,
    SPLIT_SUMMARY_NAME,
    TEST_MANIFEST_NAME,
    TRAIN_FRACTION,
    TRAIN_MANIFEST_NAME,
    VALIDATION_MANIFEST_NAME,
    VALIDATION_SHARE_OF_HOLDOUT,
    VALID_IMAGE_EXTENSIONS,
    clean_label,
)

CROPPED_DIR_NAME = "CROPPED"
MANIFEST_COLUMNS = ["relative_path", "label"]
SPLIT_DIRECTORIES = {"train": "train", "validation": "validation", "test": "test"}
SPLIT_MANIFESTS = {
    "train": TRAIN_MANIFEST_NAME,
    "validation": VALIDATION_MANIFEST_NAME,
    "test": TEST_MANIFEST_NAME,
}


@dataclass(frozen=True)
class DatasetSplit:
    train_raw: pd.DataFrame
    train_balanced: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def label_from_relative_path(relative_path: Path) -> str | None:
    parts = relative_path.parts
    if len(parts) < 3 or parts[0] not in RAW_CATEGORIES or CROPPED_DIR_NAME not in parts[:-1]:
        return None
    return parts[0]


def index_images(input_dir: Path) -> pd.DataFrame:
    records = []
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
            continue
        relative_path = path.relative_to(input_dir)
        label = label_from_relative_path(relative_path)
        if label is None:
            continue
        records.append(
            {
                "relative_path": relative_path.as_posix(),
                "label": label,
                "clean_label": clean_label(label),
                "sha256": file_sha256(path),
                "is_feedback": path.name.startswith(FEEDBACK_FILE_PREFIX),
            }
        )
    frame = pd.DataFrame(
        records, columns=["relative_path", "label", "clean_label", "sha256", "is_feedback"]
    )
    return frame.sort_values("relative_path", ignore_index=True)


def deduplicate_by_content(images: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    prioritized = images.sort_values(
        ["sha256", "is_feedback", "relative_path"], ascending=[True, False, True]
    )
    unique = prioritized.drop_duplicates(subset="sha256", keep="first")
    unique = unique.sort_values("relative_path", ignore_index=True)
    return unique, len(images) - len(unique)


def stratified_split(images: pd.DataFrame, seed: int = SEED) -> DatasetSplit:
    train_raw, holdout = train_test_split(
        images,
        train_size=TRAIN_FRACTION,
        shuffle=True,
        random_state=seed,
        stratify=images["label"],
    )
    validation, test = train_test_split(
        holdout,
        test_size=VALIDATION_SHARE_OF_HOLDOUT,
        shuffle=True,
        random_state=seed,
        stratify=holdout["label"],
    )
    sampler = RandomOverSampler(random_state=seed)
    resampled_paths, resampled_labels = sampler.fit_resample(
        train_raw[["relative_path"]], train_raw["label"]
    )
    train_balanced = pd.DataFrame(
        {
            "relative_path": resampled_paths["relative_path"].to_numpy(),
            "label": resampled_labels.to_numpy(),
        }
    )
    return DatasetSplit(
        train_raw=train_raw.reset_index(drop=True),
        train_balanced=train_balanced,
        validation=validation.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )


def leakage_check_passed(split: DatasetSplit) -> bool:
    train_hashes = set(split.train_raw["sha256"])
    validation_hashes = set(split.validation["sha256"])
    test_hashes = set(split.test["sha256"])
    return not (
        train_hashes & validation_hashes
        or train_hashes & test_hashes
        or validation_hashes & test_hashes
    )


def class_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["label"].map(clean_label).value_counts()
    return {clean_label(category): int(counts.get(clean_label(category), 0)) for category in RAW_CATEGORIES}


def build_summary(indexed: pd.DataFrame, duplicates_removed: int, split: DatasetSplit) -> dict:
    return {
        "seed": SEED,
        "total_indexed": int(len(indexed)),
        "duplicates_removed": int(duplicates_removed),
        "feedback_images": int(indexed["is_feedback"].sum()),
        "sizes": {
            "train_before_oversampling": int(len(split.train_raw)),
            "train_after_oversampling": int(len(split.train_balanced)),
            "validation": int(len(split.validation)),
            "test": int(len(split.test)),
        },
        "class_counts": {
            "train_before_oversampling": class_counts(split.train_raw),
            "train_after_oversampling": class_counts(split.train_balanced),
            "validation": class_counts(split.validation),
            "test": class_counts(split.test),
        },
        "leakage_check_passed": leakage_check_passed(split),
    }


def materialize_split(
    input_dir: Path, output_dir: Path, split_name: str, manifest: pd.DataFrame
) -> None:
    split_dir = output_dir / SPLIT_DIRECTORIES[split_name]
    split_dir.mkdir(parents=True, exist_ok=True)
    for relative_path in manifest["relative_path"].drop_duplicates():
        destination = split_dir / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(input_dir / relative_path, destination)
    manifest[MANIFEST_COLUMNS].to_csv(split_dir / SPLIT_MANIFESTS[split_name], index=False)


def run(input_dir: Path, output_dir: Path) -> dict:
    indexed = index_images(input_dir)
    if indexed.empty:
        raise ValueError(f"No se encontraron imágenes CROPPED válidas en {input_dir}")
    unique, duplicates_removed = deduplicate_by_content(indexed)
    split = stratified_split(unique)
    summary = build_summary(indexed, duplicates_removed, split)
    if not summary["leakage_check_passed"]:
        raise RuntimeError("Leakage detectado: existen hashes compartidos entre particiones")
    materialize_split(input_dir, output_dir, "train", split.train_balanced)
    materialize_split(input_dir, output_dir, "validation", split.validation)
    materialize_split(input_dir, output_dir, "test", split.test)
    summary_dir = output_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / SPLIT_SUMMARY_NAME).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("/opt/ml/processing/input/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("/opt/ml/processing/output"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = run(args.input_dir, args.output_dir)
    print(json.dumps(summary["sizes"]), flush=True)
    print(f"leakage_check_passed={summary['leakage_check_passed']}", flush=True)


if __name__ == "__main__":
    main()
