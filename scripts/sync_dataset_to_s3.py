from __future__ import annotations

import argparse
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common.constants import (
    CLEAN_CLASS_NAMES,
    LAB_INBOX_PREFIX,
    PROCESSED_PREFIX,
    RAW_CATEGORIES,
    RAW_PREFIX,
    SEED,
    STACK_NAME,
    TEST_MANIFEST_NAME,
    VALID_IMAGE_EXTENSIONS,
    clean_label,
)

KAGGLE_DATASET = "prahladmehandiratta/cervical-cancer-largest-dataset-sipakmed"
DEFAULT_DATASET_DIR = Path.home() / ".cache/kagglehub/datasets" / KAGGLE_DATASET / "versions/1"
LAB_INBOX_INDEX_KEY = f"{LAB_INBOX_PREFIX}lab_inbox.json"
CONTENT_TYPES = {".bmp": "image/bmp", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def resolve_bucket(cloudformation_client, stack_name: str = STACK_NAME) -> str:
    stack = cloudformation_client.describe_stacks(StackName=stack_name)["Stacks"][0]
    outputs = {item["OutputKey"]: item["OutputValue"] for item in stack.get("Outputs", [])}
    return outputs["BucketName"]


def resolve_dataset_dir(dataset_dir: Path | None) -> Path:
    if dataset_dir is not None:
        return dataset_dir
    if DEFAULT_DATASET_DIR.exists():
        return DEFAULT_DATASET_DIR
    import kagglehub

    return Path(kagglehub.dataset_download(KAGGLE_DATASET))


def list_cropped_images(dataset_dir: Path) -> list[Path]:
    images = []
    for category in RAW_CATEGORIES:
        for path in sorted((dataset_dir / category).rglob("*")):
            if (
                path.is_file()
                and path.suffix.lower() in VALID_IMAGE_EXTENSIONS
                and "CROPPED" in path.relative_to(dataset_dir).parts[:-1]
            ):
                images.append(path)
    return images


def existing_keys(s3_client, bucket: str, prefix: str) -> set[str]:
    keys = set()
    for page in s3_client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys.update(item["Key"] for item in page.get("Contents", []))
    return keys


def upload_raw_dataset(s3_client, bucket: str, dataset_dir: Path, workers: int, dry_run: bool) -> dict:
    images = list_cropped_images(dataset_dir)
    already_uploaded = existing_keys(s3_client, bucket, RAW_PREFIX)
    pending = [
        (path, f"{RAW_PREFIX}{path.relative_to(dataset_dir).as_posix()}")
        for path in images
        if f"{RAW_PREFIX}{path.relative_to(dataset_dir).as_posix()}" not in already_uploaded
    ]
    total_bytes = sum(path.stat().st_size for path, _ in pending)
    print(
        f"Imágenes CROPPED locales: {len(images)} | ya en S3: {len(images) - len(pending)} | "
        f"por subir: {len(pending)} ({total_bytes / 1_048_576:.1f} MB)",
        flush=True,
    )
    if dry_run or not pending:
        return {"local_images": len(images), "uploaded": 0, "skipped": len(images) - len(pending)}
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                s3_client.upload_file,
                str(path),
                bucket,
                key,
                ExtraArgs={"ContentType": CONTENT_TYPES[path.suffix.lower()]},
            )
            for path, key in pending
        ]
        for completed, future in enumerate(as_completed(futures), start=1):
            future.result()
            if completed % 500 == 0 or completed == len(futures):
                print(f"  {completed}/{len(futures)} subidas", flush=True)
    elapsed = time.perf_counter() - started
    print(f"Subida completada en {elapsed:.1f} s", flush=True)
    return {"local_images": len(images), "uploaded": len(pending), "skipped": len(images) - len(pending)}


def find_latest_test_manifest_key(s3_client, bucket: str) -> str:
    candidates = []
    for page in s3_client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=PROCESSED_PREFIX):
        candidates.extend(
            item for item in page.get("Contents", []) if item["Key"].endswith(f"/{TEST_MANIFEST_NAME}")
        )
    if not candidates:
        raise FileNotFoundError(
            f"No existe ningún {TEST_MANIFEST_NAME} bajo s3://{bucket}/{PROCESSED_PREFIX}. "
            "Ejecuta primero el pipeline de SageMaker."
        )
    return max(candidates, key=lambda item: item["LastModified"])["Key"]


def select_lab_inbox_samples(test_manifest: pd.DataFrame, samples_per_class: int) -> pd.DataFrame:
    class_order = {name: index for index, name in enumerate(CLEAN_CLASS_NAMES)}
    shuffled = test_manifest.sample(frac=1.0, random_state=SEED).assign(
        clean_label=lambda frame: frame["label"].map(clean_label)
    )
    selected = shuffled.groupby("clean_label", sort=False).head(samples_per_class).copy()
    selected["round"] = selected.groupby("clean_label").cumcount()
    selected["class_order"] = selected["clean_label"].map(class_order)
    return selected.sort_values(["round", "class_order"]).reset_index(drop=True)


def build_lab_inbox_entries(samples: pd.DataFrame) -> list[dict]:
    entries = []
    for position, row in enumerate(samples.to_dict("records")):
        case_id = f"LAB-{101 + position}"
        extension = Path(row["relative_path"]).suffix.lower()
        entries.append(
            {
                "case_id": case_id,
                "s3_key": f"{LAB_INBOX_PREFIX}{case_id}{extension}",
                "source_key": f"{RAW_PREFIX}{row['relative_path']}",
                "ground_truth": row["clean_label"],
                "synthetic_metadata": True,
            }
        )
    return entries


def populate_lab_inbox(s3_client, bucket: str, samples_per_class: int, dry_run: bool) -> list[dict]:
    manifest_key = find_latest_test_manifest_key(s3_client, bucket)
    body = s3_client.get_object(Bucket=bucket, Key=manifest_key)["Body"].read()
    test_manifest = pd.read_csv(io.BytesIO(body))
    entries = build_lab_inbox_entries(select_lab_inbox_samples(test_manifest, samples_per_class))
    print(f"Manifiesto de test: s3://{bucket}/{manifest_key} ({len(test_manifest)} imágenes)", flush=True)
    for entry in entries:
        print(f"  {entry['case_id']} <- {entry['source_key']} ({entry['ground_truth']})", flush=True)
    if dry_run:
        return entries
    for entry in entries:
        s3_client.copy_object(
            Bucket=bucket,
            Key=entry["s3_key"],
            CopySource={"Bucket": bucket, "Key": entry["source_key"]},
        )
    s3_client.put_object(
        Bucket=bucket,
        Key=LAB_INBOX_INDEX_KEY,
        Body=json.dumps({"test_manifest_key": manifest_key, "samples": entries}, indent=2, ensure_ascii=False),
        ContentType="application/json",
    )
    print(f"Bandeja publicada en s3://{bucket}/{LAB_INBOX_INDEX_KEY}", flush=True)
    return entries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--bucket", default=None)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--populate-lab-inbox", action="store_true")
    parser.add_argument("--samples-per-class", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    session = boto3.session.Session()
    s3_client = session.client("s3")
    bucket = args.bucket or resolve_bucket(session.client("cloudformation"))
    print(f"Bucket destino: {bucket}", flush=True)
    if args.populate_lab_inbox:
        populate_lab_inbox(s3_client, bucket, args.samples_per_class, args.dry_run)
        return
    upload_raw_dataset(s3_client, bucket, resolve_dataset_dir(args.dataset_dir), args.workers, args.dry_run)


if __name__ == "__main__":
    main()
