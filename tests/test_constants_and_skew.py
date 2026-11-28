import io
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from common import constants
from common.image_ops import load_and_preprocess

SIPAKMED_DIR = (
    Path.home()
    / ".cache/kagglehub/datasets/prahladmehandiratta/cervical-cancer-largest-dataset-sipakmed/versions/1"
)


def _random_rgb_image(width: int, height: int, seed: int) -> Image.Image:
    generator = np.random.default_rng(seed)
    pixels = generator.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(pixels, mode="RGB")


def _encode(image: Image.Image, image_format: str) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def _keras_eval_batch(image_paths: list[Path]) -> np.ndarray:
    pd = pytest.importorskip("pandas")
    image_module = pytest.importorskip("tensorflow.keras.preprocessing.image")
    generator = image_module.ImageDataGenerator(rescale=1.0 / 255).flow_from_dataframe(
        pd.DataFrame({"image_path": [str(path) for path in image_paths]}),
        x_col="image_path",
        target_size=constants.IMG_SIZE,
        class_mode=None,
        color_mode=constants.COLOR_MODE,
        shuffle=False,
        batch_size=len(image_paths),
    )
    return generator[0]


def test_image_dimensions():
    assert constants.IMG_SIZE == (224, 224)
    assert constants.INPUT_SHAPE == (224, 224, 3)
    assert constants.RESIZE_INTERPOLATION == "nearest"
    assert constants.RESCALE_FACTOR == pytest.approx(1.0 / 255.0)


def test_class_order_matches_flow_from_dataframe_alphabetical_order():
    assert list(constants.RAW_CATEGORIES) == sorted(constants.RAW_CATEGORIES)
    assert dict(constants.IDX_TO_CLASS) == {
        0: "Dyskeratotic",
        1: "Koilocytotic",
        2: "Metaplastic",
        3: "Parabasal",
        4: "Superficial-Intermediate",
    }
    assert constants.NUM_CLASSES == 5
    assert all(constants.CLASS_TO_IDX[name] == idx for idx, name in constants.IDX_TO_CLASS.items())


def test_label_conversions_round_trip():
    for category in constants.RAW_CATEGORIES:
        assert constants.raw_label(constants.clean_label(category)) == category


def test_clinical_risk_mapping_covers_every_class():
    assert set(constants.CLINICAL_RISK_LEVEL) == set(constants.CLEAN_CLASS_NAMES)
    assert set(constants.HIGH_RISK_CLASSES) <= set(constants.CLEAN_CLASS_NAMES)
    assert set(constants.NORMAL_CLASSES) <= set(constants.CLEAN_CLASS_NAMES)
    for name in constants.HIGH_RISK_CLASSES:
        assert constants.CLINICAL_RISK_LEVEL[name] == "HIGH_RISK_ABNORMAL"


def test_quality_gate_defaults():
    assert constants.MIN_ACCURACY == 0.85
    assert constants.MIN_DYSKERATOTIC_RECALL == 0.85
    assert constants.MIN_KOILOCYTOTIC_RECALL == 0.60
    assert constants.PRIORITY_REVIEW_THRESHOLD == 0.30


def test_bedrock_defaults():
    assert constants.DEFAULT_BEDROCK_MODEL_ID == "us.anthropic.claude-sonnet-4-6"
    assert constants.INITIAL_ASSESSMENT_MAX_TOKENS == 1024
    assert constants.CHAT_MAX_TOKENS == 1024
    assert dict(constants.BEDROCK_THINKING) == {"type": "disabled"}


def test_resource_names_follow_convention():
    pattern = re.compile(rf"^ceca-{constants.ENV_NAME}-[a-z0-9-]+-[a-z0-9-]+$")
    names = [
        constants.COUNTER_TABLE_NAME,
        constants.SAGEMAKER_EXEC_ROLE_NAME,
        constants.RETRAIN_TRIGGER_ROLE_NAME,
        constants.CLINICAL_API_ROLE_NAME,
        constants.MODEL_PACKAGE_GROUP_NAME,
        constants.PIPELINE_NAME,
        constants.ENDPOINT_NAME,
        constants.ENDPOINT_CONFIG_NAME,
        constants.MODEL_NAME,
        constants.RETRAIN_TRIGGER_FUNCTION_NAME,
        constants.CLINICAL_API_FUNCTION_NAME,
        constants.REST_API_NAME,
        constants.GUARDRAIL_NAME,
    ]
    assert all(pattern.match(name) for name in names)
    assert constants.STACK_NAME == f"ceca-{constants.ENV_NAME}-stack"
    assert constants.MODEL_PACKAGE_GROUP_NAME == f"ceca-{constants.ENV_NAME}-xception-pckg-grp"
    assert (
        constants.bucket_name("123456789012", "us-east-1")
        == f"ceca-{constants.ENV_NAME}-data-123456789012-us-east-1"
    )


def test_default_tags():
    assert set(constants.DEFAULT_TAGS) == {
        "Project",
        "Environment",
        "ManagedBy",
        "Owner",
        "Workload",
        "AutoCleanup",
    }
    assert constants.DEFAULT_TAGS["Project"] == "cervical-cancer-mlops-aws"
    assert constants.DEFAULT_TAGS["AutoCleanup"] == "true"
    assert {"Key": "Project", "Value": "cervical-cancer-mlops-aws"} in constants.sagemaker_tags()


def test_case_id_pattern():
    pattern = re.compile(constants.CASE_ID_PATTERN)
    assert pattern.match("LAB-2026-01")
    assert not pattern.match("../etc")
    assert not pattern.match("a b")


def test_preprocess_output_contract():
    batch = load_and_preprocess(_encode(_random_rgb_image(80, 66, seed=1), "BMP"))
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32
    assert 0.0 <= float(batch.min()) and float(batch.max()) <= 1.0


def test_preprocess_converts_grayscale_and_rgba_to_rgb():
    gray = _random_rgb_image(50, 40, seed=2).convert("L")
    rgba = _random_rgb_image(50, 40, seed=3).convert("RGBA")
    assert load_and_preprocess(_encode(gray, "PNG")).shape == (1, 224, 224, 3)
    assert load_and_preprocess(_encode(rgba, "PNG")).shape == (1, 224, 224, 3)


@pytest.mark.parametrize("image_format,extension", [("BMP", ".bmp"), ("PNG", ".png")])
def test_no_training_serving_skew_against_keras(tmp_path, image_format, extension):
    image_paths = []
    for index, (width, height) in enumerate([(80, 66), (300, 251), (224, 224)]):
        path = tmp_path / f"sample_{index}{extension}"
        _random_rgb_image(width, height, seed=10 + index).save(path, format=image_format)
        image_paths.append(path)
    keras_batch = _keras_eval_batch(image_paths)
    serving_batch = np.concatenate([load_and_preprocess(path.read_bytes()) for path in image_paths])
    assert np.array_equal(keras_batch, serving_batch)


def test_bicubic_resize_would_introduce_skew(tmp_path):
    path = tmp_path / "sample.bmp"
    _random_rgb_image(80, 66, seed=99).save(path, format="BMP")
    keras_batch = _keras_eval_batch([path])
    with Image.open(path) as image:
        bicubic = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
    assert not np.array_equal(keras_batch[0], bicubic)


@pytest.mark.skipif(not SIPAKMED_DIR.exists(), reason="SIPaKMeD local cache not available")
def test_no_skew_on_real_sipakmed_images():
    image_paths = []
    for category in constants.RAW_CATEGORIES:
        cropped_dir = SIPAKMED_DIR / category / category / "CROPPED"
        image_paths.extend(sorted(cropped_dir.glob("*.bmp"))[:2])
    keras_batch = _keras_eval_batch(image_paths)
    serving_batch = np.concatenate([load_and_preprocess(path.read_bytes()) for path in image_paths])
    assert np.array_equal(keras_batch, serving_batch)
