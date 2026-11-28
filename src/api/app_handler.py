from __future__ import annotations

import base64
import json
import os
import time
from datetime import datetime, timezone
from decimal import Decimal

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from agent.clinical_agent import ClinicalAgent
from api.metrics import (
    CALL_TYPE_CHAT,
    CALL_TYPE_INITIAL,
    MetricsRecorder,
    analyze_latency_record,
    assessment_records,
    error_record,
    feedback_records,
    prediction_records,
)
from api.validation import (
    ValidationError,
    require_dict,
    validate_case_id,
    validate_class_name,
    validate_extension,
    validate_history,
    validate_pathologist_id,
    validate_probabilities,
    validate_s3_uri,
    validate_user_message,
)
from common.constants import (
    BEDROCK_MODEL_ID,
    CLEAN_CLASS_NAMES,
    COUNTER_ID,
    ENDPOINT_NAME,
    FEEDBACK_FILE_PREFIX,
    LAB_INBOX_PREFIX,
    PRESIGNED_URL_EXPIRATION_SECONDS,
    RAW_PREFIX,
    raw_label,
)
from common.prediction import build_prediction

LAB_INBOX_INDEX_KEY = f"{LAB_INBOX_PREFIX}lab_inbox.json"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
CONTENT_TYPES = {".bmp": "image/bmp", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
LAB_INBOX_PUBLIC_FIELDS = ("case_id", "s3_key", "synthetic_metadata")
RETRIES = {"max_attempts": 3, "mode": "standard"}
AWS_CONFIG = Config(retries=RETRIES)
S3_CONFIG = Config(signature_version="s3v4", retries=RETRIES)


API_ERROR_TYPES = {404: "NoEncontrado", 413: "ImagenGrande", 503: "EndpointNoDisponible"}


def elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


class ApiError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class Clients:
    def __init__(self) -> None:
        self._cache: dict = {}

    def _get(self, name: str, factory):
        if name not in self._cache:
            self._cache[name] = factory()
        return self._cache[name]

    @property
    def s3(self):
        return self._get("s3", lambda: boto3.client("s3", config=S3_CONFIG))

    @property
    def sagemaker_runtime(self):
        return self._get("sagemaker_runtime", lambda: boto3.client("sagemaker-runtime", config=AWS_CONFIG))

    @property
    def sagemaker(self):
        return self._get("sagemaker", lambda: boto3.client("sagemaker", config=AWS_CONFIG))

    @property
    def counter_table(self):
        return self._get("counter_table", lambda: boto3.resource("dynamodb").Table(os.environ["COUNTER_TABLE_NAME"]))

    @property
    def agent(self):
        return self._get(
            "agent",
            lambda: ClinicalAgent(
                os.environ["GUARDRAIL_ID"],
                os.environ["GUARDRAIL_VERSION"],
                model_id=os.environ.get("BEDROCK_MODEL_ID", BEDROCK_MODEL_ID),
            ),
        )


CLIENTS = Clients()
METRICS = MetricsRecorder()


def bucket_name() -> str:
    return os.environ["BUCKET_NAME"]


def json_default(value):
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    raise TypeError(f"Tipo no serializable: {type(value).__name__}")


def response(status_code: int, payload: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json; charset=utf-8"},
        "body": json.dumps(payload, ensure_ascii=False, default=json_default),
    }


def parse_body(event: dict) -> dict:
    raw = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        raw = base64.b64decode(raw).decode("utf-8")
    try:
        return require_dict(json.loads(raw))
    except json.JSONDecodeError as error:
        raise ValidationError("El cuerpo no es JSON válido") from error


def presigned_get(key: str) -> str:
    return CLIENTS.s3.generate_presigned_url(
        "get_object", Params={"Bucket": bucket_name(), "Key": key}, ExpiresIn=PRESIGNED_URL_EXPIRATION_SECONDS
    )


def read_image(key: str) -> bytes:
    try:
        obj = CLIENTS.s3.get_object(Bucket=bucket_name(), Key=key)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in ("NoSuchKey", "404", "AccessDenied"):
            raise ApiError(404, "La imagen no existe en S3") from error
        raise
    if obj.get("ContentLength", 0) > MAX_IMAGE_BYTES:
        raise ApiError(413, "La imagen supera 5 MB")
    return obj["Body"].read()


def object_exists(key: str) -> bool:
    try:
        CLIENTS.s3.head_object(Bucket=bucket_name(), Key=key)
        return True
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def lab_inbox(_: dict) -> dict:
    try:
        index = json.loads(CLIENTS.s3.get_object(Bucket=bucket_name(), Key=LAB_INBOX_INDEX_KEY)["Body"].read())
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") == "NoSuchKey":
            return {"samples": []}
        raise
    samples = []
    for entry in index.get("samples", []):
        sample = {field: entry.get(field) for field in LAB_INBOX_PUBLIC_FIELDS}
        sample["s3_uri"] = f"s3://{bucket_name()}/{entry['s3_key']}"
        sample["image_url"] = presigned_get(entry["s3_key"])
        samples.append(sample)
    return {"samples": samples}


def case_from(body: dict, source: str | None = None) -> dict:
    case = {"case_id": validate_case_id(body.get("case_id"))}
    if source:
        case["source"] = source
    return case


def agent_payload(call, call_type: str, case_id: str) -> dict:
    try:
        payload = call().to_dict()
    except (ClientError, BotoCoreError) as error:
        print(json.dumps({"bedrock_error": str(error)}), flush=True)
        payload = {"error": "El asistente clínico no está disponible en este momento", "guardrail_blocked": False}
    METRICS.emit(*assessment_records(call_type, payload, case_id))
    return payload


def analyze(body: dict) -> dict:
    started = time.perf_counter()
    location = validate_s3_uri(body.get("s3_uri"), bucket_name())
    case = case_from(body, location.key.split("/", 1)[0])
    image = read_image(location.key)
    endpoint_started = time.perf_counter()
    try:
        result = CLIENTS.sagemaker_runtime.invoke_endpoint(
            EndpointName=os.environ.get("ENDPOINT_NAME", ENDPOINT_NAME),
            ContentType=CONTENT_TYPES[location.extension],
            Body=image,
        )
    except ClientError as error:
        print(json.dumps({"endpoint_error": str(error)}), flush=True)
        raise ApiError(503, "El endpoint de SageMaker no está disponible") from error
    prediction = json.loads(result["Body"].read())
    METRICS.emit(*prediction_records(prediction, elapsed_ms(endpoint_started), case["case_id"]))
    assessment = agent_payload(
        lambda: CLIENTS.agent.generate_initial_assessment(prediction, case), CALL_TYPE_INITIAL, case["case_id"]
    )
    METRICS.emit(analyze_latency_record(elapsed_ms(started), case["case_id"]))
    return {
        "case": case,
        "s3_uri": location.uri,
        "image_url": presigned_get(location.key),
        "prediction": prediction,
        "assessment": assessment,
    }


def chat(body: dict) -> dict:
    case = case_from(body)
    context = require_dict(body.get("prediction_context"), "prediction_context")
    prediction = build_prediction(validate_probabilities(context.get("probabilities")))
    history = validate_history(body.get("conversation_history"))
    message = validate_user_message(body.get("user_message"))
    reply = agent_payload(
        lambda: CLIENTS.agent.chat_turn(prediction, history, message, case), CALL_TYPE_CHAT, case["case_id"]
    )
    return {"case": case, "reply": reply}


def feedback_key(validated_class: str, case_id: str, extension: str) -> str:
    label = raw_label(validated_class)
    return f"{RAW_PREFIX}{label}/{label}/CROPPED/{FEEDBACK_FILE_PREFIX}{case_id}{extension}"


def counter_status(item: dict) -> dict:
    return {
        "validated_images_count": item.get("validated_images_count", 0),
        "retrain_threshold": item.get("retrain_threshold"),
        "last_pipeline_execution_arn": item.get("last_pipeline_execution_arn"),
        "last_case_id": item.get("last_case_id"),
        "updated_at": item.get("updated_at"),
    }


def feedback(body: dict) -> dict:
    location = validate_s3_uri(body.get("s3_uri"), bucket_name())
    case_id = validate_case_id(body.get("case_id"))
    predicted_class = validate_class_name(body.get("predicted_class"), "predicted_class")
    validated_class = validate_class_name(body.get("validated_class"), "validated_class")
    pathologist_id = validate_pathologist_id(body.get("pathologist_id"))
    if not object_exists(location.key):
        raise ApiError(404, "La imagen no existe en S3")
    destination = feedback_key(validated_class, case_id, location.extension)
    previous = [
        key
        for key in (feedback_key(name, case_id, location.extension) for name in CLEAN_CLASS_NAMES)
        if object_exists(key)
    ]
    for key in previous:
        if key != destination:
            CLIENTS.s3.delete_object(Bucket=bucket_name(), Key=key)
    CLIENTS.s3.copy_object(
        Bucket=bucket_name(),
        Key=destination,
        CopySource={"Bucket": bucket_name(), "Key": location.key},
        ContentType=CONTENT_TYPES[location.extension],
        MetadataDirective="REPLACE",
        Metadata={
            "case-id": case_id,
            "predicted-class": predicted_class,
            "validated-class": validated_class,
            "pathologist-id": pathologist_id,
        },
    )
    now = datetime.now(timezone.utc).isoformat()
    if previous:
        item = CLIENTS.counter_table.get_item(Key={"counter_id": COUNTER_ID}).get("Item", {})
        status = "updated"
    else:
        item = CLIENTS.counter_table.update_item(
            Key={"counter_id": COUNTER_ID},
            UpdateExpression=(
                "ADD validated_images_count :inc "
                "SET last_case_id = :case_id, last_validated_class = :validated, "
                "last_pathologist_id = :pathologist, updated_at = :now"
            ),
            ExpressionAttributeValues={
                ":inc": 1,
                ":case_id": case_id,
                ":validated": validated_class,
                ":pathologist": pathologist_id,
                ":now": now,
            },
            ReturnValues="ALL_NEW",
        )["Attributes"]
        status = "recorded"
    METRICS.emit(*feedback_records(predicted_class, validated_class, status, case_id))
    return {
        "status": status,
        "case_id": case_id,
        "is_correction": predicted_class != validated_class,
        "feedback_s3_uri": f"s3://{bucket_name()}/{destination}",
        **counter_status(item),
    }


def retrain_status(_: dict) -> dict:
    item = CLIENTS.counter_table.get_item(Key={"counter_id": COUNTER_ID}).get("Item", {})
    status = counter_status(item)
    arn = status["last_pipeline_execution_arn"]
    if arn:
        try:
            execution = CLIENTS.sagemaker.describe_pipeline_execution(PipelineExecutionArn=arn)
            status["pipeline_execution_status"] = execution["PipelineExecutionStatus"]
        except ClientError as error:
            print(json.dumps({"pipeline_status_error": str(error)}), flush=True)
            status["pipeline_execution_status"] = "Unknown"
    return status


ROUTES = {
    ("GET", "/lab-inbox"): lab_inbox,
    ("POST", "/analyze"): analyze,
    ("POST", "/chat"): chat,
    ("POST", "/feedback"): feedback,
    ("GET", "/retrain-status"): retrain_status,
}


def handler(event, context):
    method = event.get("httpMethod")
    route = ROUTES.get((method, event.get("resource")))
    if route is None:
        return response(404, {"error": "Ruta no encontrada"})
    path = event.get("resource")
    try:
        body = parse_body(event) if method == "POST" else {}
        return response(200, route(body))
    except ValidationError as error:
        METRICS.emit(error_record("Validacion", path))
        return response(400, {"error": str(error)})
    except ApiError as error:
        METRICS.emit(error_record(API_ERROR_TYPES.get(error.status_code, f"HTTP{error.status_code}"), path))
        return response(error.status_code, {"error": error.message})
    except Exception as error:
        print(json.dumps({"unhandled_error": repr(error)}), flush=True)
        METRICS.emit(error_record("Interno", path))
        return response(500, {"error": "Error interno"})
