import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from common.prediction import build_prediction
from inference import inference


def _bmp_bytes(width: int = 90, height: int = 70) -> bytes:
    pixels = np.random.default_rng(5).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="RGB").save(buffer, format="BMP")
    return buffer.getvalue()


def test_build_prediction_contract_high_risk():
    result = build_prediction([0.9842, 0.0115, 0.0028, 0.0010, 0.0005])
    assert result["predicted_class"] == "Dyskeratotic"
    assert result["raw_label"] == "im_Dyskeratotic"
    assert result["predicted_index"] == 0
    assert result["confidence"] == 0.9842
    assert result["risk_level"] == "HIGH_RISK_ABNORMAL"
    assert result["requires_priority_review"] is True
    assert list(result["probabilities"]) == [
        "Dyskeratotic",
        "Koilocytotic",
        "Metaplastic",
        "Parabasal",
        "Superficial-Intermediate",
    ]
    assert result["model_metadata"] == {"architecture": "Xception", "input_resolution": "224x224", "dataset": "SIPaKMeD"}


def test_priority_review_triggers_on_abnormal_mass_even_if_top_class_is_benign():
    result = build_prediction([0.15, 0.20, 0.60, 0.03, 0.02])
    assert result["predicted_class"] == "Metaplastic"
    assert result["risk_level"] == "BENIGN_REACTIVE"
    assert result["abnormal_probability"] == 0.35
    assert result["requires_priority_review"] is True


def test_priority_review_false_for_clearly_normal():
    result = build_prediction([0.01, 0.02, 0.02, 0.05, 0.90])
    assert result["risk_level"] == "NORMAL"
    assert result["requires_priority_review"] is False


def test_build_prediction_rejects_wrong_length():
    with pytest.raises(ValueError):
        build_prediction([0.5, 0.5])


@pytest.mark.parametrize("content_type", ["application/x-image", "image/bmp", "IMAGE/BMP; charset=binary"])
def test_input_handler_produces_tf_serving_payload(content_type):
    context = SimpleNamespace(request_content_type=content_type)
    payload = json.loads(inference.input_handler(io.BytesIO(_bmp_bytes()), context))
    instances = np.asarray(payload["instances"], dtype=np.float32)
    assert instances.shape == (1, 224, 224, 3)
    assert 0.0 <= instances.min() and instances.max() <= 1.0


def test_input_handler_rejects_unsupported_content_type():
    with pytest.raises(ValueError):
        inference.input_handler(io.BytesIO(b"{}"), SimpleNamespace(request_content_type="application/json"))


def test_output_handler_returns_contract():
    response = SimpleNamespace(
        status_code=200, content=json.dumps({"predictions": [[0.05, 0.80, 0.10, 0.03, 0.02]]}).encode()
    )
    body, content_type = inference.output_handler(response, SimpleNamespace())
    result = json.loads(body)
    assert content_type == "application/json"
    assert result["predicted_class"] == "Koilocytotic"
    assert result["requires_priority_review"] is True


def test_output_handler_propagates_tf_serving_errors():
    response = SimpleNamespace(status_code=400, content=b"bad request")
    with pytest.raises(ValueError, match="bad request"):
        inference.output_handler(response, SimpleNamespace())
