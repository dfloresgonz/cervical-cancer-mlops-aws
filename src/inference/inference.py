import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.image_ops import load_and_preprocess
from common.prediction import build_prediction

SUPPORTED_CONTENT_TYPES = ("application/x-image", "image/bmp", "image/png", "image/jpeg")
RESPONSE_CONTENT_TYPE = "application/json"


def input_handler(data, context):
    content_type = (context.request_content_type or "").split(";")[0].strip().lower()
    if content_type not in SUPPORTED_CONTENT_TYPES:
        raise ValueError(f"Content-Type no soportado: {content_type}")
    image_bytes = data.read() if hasattr(data, "read") else data
    batch = load_and_preprocess(image_bytes)
    return json.dumps({"instances": batch.tolist()})


def output_handler(response, context):
    if response.status_code != 200:
        raise ValueError(response.content.decode("utf-8"))
    predictions = json.loads(response.content)["predictions"]
    return json.dumps(build_prediction(predictions[0])), RESPONSE_CONTENT_TYPE
