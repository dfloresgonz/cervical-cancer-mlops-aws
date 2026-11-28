from __future__ import annotations

from typing import Sequence

from common.constants import (
    CLINICAL_RISK_LEVEL,
    HIGH_RISK_CLASSES,
    IDX_TO_CLASS,
    NUM_CLASSES,
    PRIORITY_REVIEW_THRESHOLD,
    raw_label,
)

MODEL_METADATA = {"architecture": "Xception", "input_resolution": "224x224", "dataset": "SIPaKMeD"}


def build_prediction(probabilities: Sequence[float]) -> dict:
    if len(probabilities) != NUM_CLASSES:
        raise ValueError(f"Se esperaban {NUM_CLASSES} probabilidades y llegaron {len(probabilities)}")
    values = [float(value) for value in probabilities]
    predicted_index = max(range(NUM_CLASSES), key=values.__getitem__)
    predicted_class = IDX_TO_CLASS[predicted_index]
    by_class = {IDX_TO_CLASS[index]: round(value, 4) for index, value in enumerate(values)}
    abnormal_probability = sum(values[index] for index, name in IDX_TO_CLASS.items() if name in HIGH_RISK_CLASSES)
    return {
        "predicted_class": predicted_class,
        "raw_label": raw_label(predicted_class),
        "predicted_index": predicted_index,
        "confidence": round(values[predicted_index], 4),
        "risk_level": CLINICAL_RISK_LEVEL[predicted_class],
        "requires_priority_review": abnormal_probability >= PRIORITY_REVIEW_THRESHOLD,
        "abnormal_probability": round(abnormal_probability, 4),
        "probabilities": by_class,
        "model_metadata": dict(MODEL_METADATA),
    }
