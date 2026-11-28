import io

import numpy as np
from PIL import Image

from common.constants import IMG_HEIGHT, IMG_WIDTH, RESCALE_FACTOR

RESAMPLING_FILTER = Image.Resampling.NEAREST


def decode_rgb_image(image_bytes: bytes) -> Image.Image:
    with Image.open(io.BytesIO(image_bytes)) as image:
        return image.convert("RGB") if image.mode != "RGB" else image.copy()


def image_to_array(image: Image.Image) -> np.ndarray:
    if image.size != (IMG_WIDTH, IMG_HEIGHT):
        image = image.resize((IMG_WIDTH, IMG_HEIGHT), RESAMPLING_FILTER)
    pixels = np.asarray(image, dtype=np.float32).copy()
    pixels *= np.float32(RESCALE_FACTOR)
    return pixels


def load_and_preprocess(image_bytes: bytes) -> np.ndarray:
    return np.expand_dims(image_to_array(decode_rgb_image(image_bytes)), axis=0)
