import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("imblearn")

from common.constants import RAW_CATEGORIES, SEED, clean_label
from processing import preprocess

SIPAKMED_DIR = (
    Path.home()
    / ".cache/kagglehub/datasets/prahladmehandiratta/cervical-cancer-largest-dataset-sipakmed/versions/1"
)


def _write_random_file(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.random.default_rng(seed).bytes(64))


def _build_dataset(root: Path, images_per_class: int = 20, nested: bool = True) -> None:
    seed = 0
    for category in RAW_CATEGORIES:
        cropped = root / category / category / "CROPPED" if nested else root / category / "CROPPED"
        for index in range(images_per_class + RAW_CATEGORIES.index(category)):
            seed += 1
            _write_random_file(cropped / f"{index:03d}_01.bmp", seed)
        _write_random_file(root / category / category / f"slide_{category}.bmp", 10_000 + seed)
        _write_random_file(cropped / f"{category}.dat", 20_000 + seed)
    (root / ".DS_Store").write_bytes(b"x")


def test_index_only_cropped_images(tmp_path):
    _build_dataset(tmp_path)
    indexed = preprocess.index_images(tmp_path)
    assert len(indexed) == sum(20 + i for i in range(len(RAW_CATEGORIES)))
    assert indexed["relative_path"].str.contains("/CROPPED/").all()
    assert set(indexed["label"]) == set(RAW_CATEGORIES)
    assert list(indexed["relative_path"]) == sorted(indexed["relative_path"])


def test_index_supports_flat_structure(tmp_path):
    _build_dataset(tmp_path, nested=False)
    indexed = preprocess.index_images(tmp_path)
    assert len(indexed) == sum(20 + i for i in range(len(RAW_CATEGORIES)))


def test_deduplication_prefers_feedback_label(tmp_path):
    original = tmp_path / "im_Koilocytotic/im_Koilocytotic/CROPPED/001_01.bmp"
    feedback = tmp_path / "im_Dyskeratotic/im_Dyskeratotic/CROPPED/feedback_LAB-101.bmp"
    _write_random_file(original, 7)
    _write_random_file(feedback, 7)
    _write_random_file(tmp_path / "im_Parabasal/im_Parabasal/CROPPED/002_01.bmp", 8)
    unique, removed = preprocess.deduplicate_by_content(preprocess.index_images(tmp_path))
    assert removed == 1
    assert len(unique) == 2
    kept = unique[unique["relative_path"].str.contains("feedback_")]
    assert kept["label"].tolist() == ["im_Dyskeratotic"]


def test_split_proportions_and_oversampling_only_in_train(tmp_path):
    _build_dataset(tmp_path, images_per_class=40)
    images, _ = preprocess.deduplicate_by_content(preprocess.index_images(tmp_path))
    split = preprocess.stratified_split(images)
    total = len(images)
    assert len(split.train_raw) + len(split.validation) + len(split.test) == total
    assert abs(len(split.train_raw) - 0.8 * total) <= 1
    assert abs(len(split.validation) - len(split.test)) <= 1
    balanced_counts = split.train_balanced["label"].value_counts()
    assert balanced_counts.nunique() == 1
    assert balanced_counts.iloc[0] == split.train_raw["label"].value_counts().max()
    assert not split.validation["relative_path"].duplicated().any()
    assert not split.test["relative_path"].duplicated().any()
    assert preprocess.leakage_check_passed(split)


def test_leakage_check_detects_shared_hash(tmp_path):
    _build_dataset(tmp_path)
    images, _ = preprocess.deduplicate_by_content(preprocess.index_images(tmp_path))
    split = preprocess.stratified_split(images)
    leaked_test = pd.concat([split.test, split.train_raw.head(1)], ignore_index=True)
    leaked = preprocess.DatasetSplit(split.train_raw, split.train_balanced, split.validation, leaked_test)
    assert not preprocess.leakage_check_passed(leaked)


def test_run_materializes_channels_and_summary(tmp_path):
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "output"
    _build_dataset(raw_dir)
    summary = preprocess.run(raw_dir, output_dir)
    assert summary["leakage_check_passed"] is True
    for split_name, manifest_name in preprocess.SPLIT_MANIFESTS.items():
        split_dir = output_dir / preprocess.SPLIT_DIRECTORIES[split_name]
        manifest = pd.read_csv(split_dir / manifest_name)
        assert list(manifest.columns) == ["relative_path", "label"]
        assert all((split_dir / path).is_file() for path in manifest["relative_path"])
        assert not any(Path(path).is_absolute() for path in manifest["relative_path"])
    train_manifest = pd.read_csv(output_dir / "train" / "train_manifest.csv")
    assert len(train_manifest) == summary["sizes"]["train_after_oversampling"]
    persisted = json.loads((output_dir / "summary" / "split_summary.json").read_text())
    assert persisted == summary


@pytest.mark.skipif(not SIPAKMED_DIR.exists(), reason="SIPaKMeD local cache not available")
def test_reproduces_notebook_split_on_sipakmed():
    from imblearn.over_sampling import RandomOverSampler
    from sklearn.model_selection import train_test_split

    images, removed = preprocess.deduplicate_by_content(preprocess.index_images(SIPAKMED_DIR))
    assert removed == 0
    assert len(images) == 4049
    split = preprocess.stratified_split(images)

    notebook_rows = []
    for category in RAW_CATEGORIES:
        category_path = SIPAKMED_DIR / category / category / "CROPPED"
        for name in sorted(
            f for f in category_path.iterdir() if f.suffix.lower() in (".bmp", ".jpg", ".jpeg", ".png")
        ):
            notebook_rows.append({"image_path": f"{category}/{category}/CROPPED/{name.name}", "label": category})
    notebook_df = pd.DataFrame(notebook_rows)
    nb_train, nb_temp = train_test_split(
        notebook_df, train_size=0.80, shuffle=True, random_state=SEED, stratify=notebook_df["label"]
    )
    nb_valid, nb_test = train_test_split(
        nb_temp, test_size=0.50, shuffle=True, random_state=SEED, stratify=nb_temp["label"]
    )
    nb_x, nb_y = RandomOverSampler(random_state=SEED).fit_resample(nb_train[["image_path"]], nb_train["label"])

    assert list(split.train_raw["relative_path"]) == list(nb_train["image_path"])
    assert list(split.validation["relative_path"]) == list(nb_valid["image_path"])
    assert list(split.test["relative_path"]) == list(nb_test["image_path"])
    assert list(split.train_balanced["relative_path"]) == list(nb_x["image_path"])
    assert (len(split.train_raw), len(split.validation), len(split.test)) == (3239, 405, 405)
    assert len(split.train_balanced) == 3325
    assert set(split.train_balanced["label"].value_counts()) == {665}
    test_support = split.test["label"].map(clean_label).value_counts().to_dict()
    assert test_support == {
        "Dyskeratotic": 82,
        "Koilocytotic": 82,
        "Metaplastic": 80,
        "Parabasal": 78,
        "Superficial-Intermediate": 83,
    }
