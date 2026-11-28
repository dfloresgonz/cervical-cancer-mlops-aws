import argparse
import io
import json
import shutil
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

tf = pytest.importorskip("tensorflow")
pytest.importorskip("imblearn")

from common.constants import RAW_CATEGORIES
from common.image_ops import load_and_preprocess
from inference import inference
from processing import preprocess
from training import evaluate, train

SIPAKMED_DIR = (
    Path.home()
    / ".cache/kagglehub/datasets/prahladmehandiratta/cervical-cancer-largest-dataset-sipakmed/versions/1"
)
IMAGES_PER_CLASS = 10

pytestmark = pytest.mark.skipif(not SIPAKMED_DIR.exists(), reason="SIPaKMeD local cache not available")


@pytest.fixture(scope="module")
def trained_artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    raw_dir = root / "raw"
    for category in RAW_CATEGORIES:
        source_dir = SIPAKMED_DIR / category / category / "CROPPED"
        target_dir = raw_dir / category / category / "CROPPED"
        target_dir.mkdir(parents=True)
        for image in sorted(source_dir.glob("*.bmp"))[:IMAGES_PER_CLASS]:
            shutil.copy2(image, target_dir / image.name)
    processed_dir = root / "processed"
    preprocess.run(raw_dir, processed_dir)
    model_dir = root / "model"
    output_data_dir = root / "output"
    train.train(
        argparse.Namespace(
            epochs=1,
            batch_size=8,
            learning_rate=1e-4,
            max_images_per_class=None,
            train_dir=str(processed_dir / "train"),
            validation_dir=str(processed_dir / "validation"),
            model_dir=str(model_dir),
            output_data_dir=str(output_data_dir),
        )
    )
    tarball = root / "model.tar.gz"
    with tarfile.open(tarball, "w:gz") as archive:
        for item in model_dir.iterdir():
            archive.add(item, arcname=item.name)
    return SimpleNamespace(
        processed_dir=processed_dir, model_dir=model_dir, output_data_dir=output_data_dir, tarball=tarball, root=root
    )


def test_model_dir_layout_is_tf_serving_ready(trained_artifacts):
    model_dir = trained_artifacts.model_dir
    assert (model_dir / "1" / "saved_model.pb").is_file()
    assert (model_dir / "1" / "variables").is_dir()
    assert (model_dir / "best_xception_cervical.keras").is_file()
    assert json.loads((model_dir / "class_indices.json").read_text()) == {
        category: index for index, category in enumerate(RAW_CATEGORIES)
    }
    assert (model_dir / "code" / "inference.py").is_file()
    assert (model_dir / "code" / "requirements.txt").is_file()
    assert (model_dir / "code" / "common" / "constants.py").is_file()
    assert not list((model_dir / "code").rglob("__pycache__"))
    history = json.loads((trained_artifacts.output_data_dir / "training_history.json").read_text())
    assert history["epochs_run"] == 1


def test_saved_model_signature(trained_artifacts):
    signature = tf.saved_model.load(str(trained_artifacts.model_dir / "1")).signatures["serving_default"]
    assert list(signature.structured_input_signature[1]) == ["image"]
    assert list(signature.structured_outputs) == ["probabilities"]


def test_evaluate_on_model_tarball(trained_artifacts):
    evaluation_dir = trained_artifacts.root / "evaluation"
    report = evaluate.run(trained_artifacts.tarball, trained_artifacts.processed_dir / "test", evaluation_dir, 8)
    persisted = json.loads((evaluation_dir / "evaluation.json").read_text())
    assert persisted == report
    test_size = len(pd.read_csv(trained_artifacts.processed_dir / "test" / "test_manifest.csv"))
    supports = [value["support"] for value in report["classification_metrics"]["per_class"].values()]
    assert sum(supports) == test_size
    assert 0.0 <= report["classification_metrics"]["accuracy"]["value"] <= 1.0


def test_serving_chain_matches_keras_checkpoint(trained_artifacts):
    keras_model = tf.keras.models.load_model(str(trained_artifacts.model_dir / "best_xception_cervical.keras"))
    signature = tf.saved_model.load(str(trained_artifacts.model_dir / "1")).signatures["serving_default"]
    test_dir = trained_artifacts.processed_dir / "test"
    for relative_path in pd.read_csv(test_dir / "test_manifest.csv")["relative_path"].head(3):
        image_bytes = (test_dir / relative_path).read_bytes()
        request = json.loads(
            inference.input_handler(io.BytesIO(image_bytes), SimpleNamespace(request_content_type="image/bmp"))
        )
        served = signature(image=tf.constant(request["instances"], dtype=tf.float32))["probabilities"].numpy()
        response = SimpleNamespace(status_code=200, content=json.dumps({"predictions": served.tolist()}).encode())
        body, _ = inference.output_handler(response, SimpleNamespace())
        expected = keras_model.predict(load_and_preprocess(image_bytes), verbose=0)[0]
        np.testing.assert_allclose(served[0], expected, atol=1e-5)
        assert json.loads(body)["predicted_index"] == int(np.argmax(expected))
