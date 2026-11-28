from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from common.constants import (
    ALLOWED_ANALYZE_PREFIXES,
    CASE_ID_PATTERN,
    CLEAN_CLASS_NAMES,
    VALID_IMAGE_EXTENSIONS,
)

PATHOLOGIST_ID_PATTERN = r"^[A-Za-z0-9-]{2,40}$"
MAX_HISTORY_ENTRIES = 40
MAX_HISTORY_TEXT_CHARS = 8000
MAX_USER_MESSAGE_CHARS = 2000


class ValidationError(ValueError):
    pass


@dataclass(frozen=True)
class S3Location:
    bucket: str
    key: str

    @property
    def extension(self) -> str:
        return PurePosixPath(self.key).suffix.lower()

    @property
    def uri(self) -> str:
        return f"s3://{self.bucket}/{self.key}"


def require_dict(value, name: str = "body") -> dict:
    if not isinstance(value, dict):
        raise ValidationError(f"{name} debe ser un objeto JSON")
    return value


def validate_case_id(value) -> str:
    if not isinstance(value, str) or not re.fullmatch(CASE_ID_PATTERN, value):
        raise ValidationError("case_id inválido: 3 a 40 caracteres alfanuméricos o guiones")
    return value


def validate_pathologist_id(value) -> str:
    if not isinstance(value, str) or not re.fullmatch(PATHOLOGIST_ID_PATTERN, value):
        raise ValidationError("pathologist_id inválido: 2 a 40 caracteres alfanuméricos o guiones")
    return value


def validate_class_name(value, field_name: str) -> str:
    if value not in CLEAN_CLASS_NAMES:
        raise ValidationError(f"{field_name} debe ser una de: {', '.join(CLEAN_CLASS_NAMES)}")
    return value


def validate_extension(value) -> str:
    if not isinstance(value, str) or value.lower() not in VALID_IMAGE_EXTENSIONS:
        raise ValidationError(f"file_extension debe ser una de: {', '.join(VALID_IMAGE_EXTENSIONS)}")
    return value.lower()


def validate_s3_uri(value, bucket: str, allowed_prefixes: tuple[str, ...] = ALLOWED_ANALYZE_PREFIXES) -> S3Location:
    if not isinstance(value, str) or not value.startswith("s3://"):
        raise ValidationError("s3_uri debe tener la forma s3://bucket/clave")
    location_bucket, _, key = value[len("s3://") :].partition("/")
    if location_bucket != bucket:
        raise ValidationError("s3_uri debe pertenecer al bucket del proyecto")
    parts = PurePosixPath(key).parts
    if not key or ".." in parts or "." in parts or "//" in key or key.startswith("/"):
        raise ValidationError("s3_uri contiene una ruta no permitida")
    if not key.startswith(allowed_prefixes):
        raise ValidationError(f"s3_uri debe empezar por {' o '.join(allowed_prefixes)}")
    location = S3Location(location_bucket, key)
    validate_extension(location.extension)
    return location


def validate_probabilities(value) -> list[float]:
    probabilities = require_dict(value, "prediction_context.probabilities")
    if set(probabilities) != set(CLEAN_CLASS_NAMES):
        raise ValidationError("prediction_context.probabilities debe tener exactamente las 5 clases")
    values = []
    for name in CLEAN_CLASS_NAMES:
        number = probabilities[name]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
            raise ValidationError(f"Probabilidad inválida para {name}")
        if not 0.0 <= float(number) <= 1.0:
            raise ValidationError(f"Probabilidad fuera de rango para {name}")
        values.append(float(number))
    if not math.isclose(sum(values), 1.0, abs_tol=0.01):
        raise ValidationError("Las probabilidades deben sumar 1")
    return values


def validate_user_message(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError("user_message es obligatorio")
    if len(value) > MAX_USER_MESSAGE_CHARS:
        raise ValidationError(f"user_message supera {MAX_USER_MESSAGE_CHARS} caracteres")
    return value.strip()


def validate_history(value) -> list[dict]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > MAX_HISTORY_ENTRIES:
        raise ValidationError(f"conversation_history debe ser una lista de hasta {MAX_HISTORY_ENTRIES} mensajes")
    history = []
    for entry in value:
        entry = require_dict(entry, "conversation_history[]")
        role = entry.get("role")
        text = entry.get("text")
        if role not in ("user", "assistant") or not isinstance(text, str) or len(text) > MAX_HISTORY_TEXT_CHARS:
            raise ValidationError("Cada mensaje del historial necesita role (user/assistant) y text")
        history.append({"role": role, "text": text, "guardrail_blocked": bool(entry.get("guardrail_blocked"))})
    return history
