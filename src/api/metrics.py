from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable

from agent.prompts import OUT_OF_SCOPE_REPLY
from common.constants import BEDROCK_PRICE_USD_PER_MTOK, CLINICAL_METRICS_NAMESPACE, LOW_CONFIDENCE_THRESHOLD

COUNT = "Count"
MILLISECONDS = "Milliseconds"
NONE = "None"
PERCENT = "Percent"

CALL_TYPE_INITIAL = "InformeInicial"
CALL_TYPE_CHAT = "Chat"
GUARDRAIL_STAGE_INPUT = "Entrada"
GUARDRAIL_STAGE_OUTPUT = "Salida"
UNKNOWN_TOPIC = "OtraPolitica"


@dataclass
class MetricRecord:
    metrics: dict[str, tuple[float, str]]
    dimensions: dict[str, str] = field(default_factory=dict)
    properties: dict[str, object] = field(default_factory=dict)


def estimated_cost_usd(usage: dict) -> float:
    return sum(usage.get(key, 0) * price for key, price in BEDROCK_PRICE_USD_PER_MTOK.items()) / 1_000_000


def emf_document(record: MetricRecord, namespace: str, timestamp_ms: int) -> dict:
    return {
        "_aws": {
            "Timestamp": timestamp_ms,
            "CloudWatchMetrics": [
                {
                    "Namespace": namespace,
                    "Dimensions": [sorted(record.dimensions)],
                    "Metrics": [{"Name": name, "Unit": unit} for name, (_, unit) in record.metrics.items()],
                }
            ],
        },
        **record.properties,
        **record.dimensions,
        **{name: value for name, (value, _) in record.metrics.items()},
    }


class MetricsRecorder:
    def __init__(self, namespace: str = CLINICAL_METRICS_NAMESPACE, writer: Callable[[str], None] | None = None):
        self.namespace = namespace
        self.writer = writer or (lambda line: print(line, flush=True))

    def emit(self, *records: MetricRecord) -> None:
        timestamp_ms = int(time.time() * 1000)
        for record in records:
            if record.metrics:
                self.writer(json.dumps(emf_document(record, self.namespace, timestamp_ms), ensure_ascii=False))


def prediction_records(prediction: dict, endpoint_latency_ms: float, case_id: str) -> list[MetricRecord]:
    confidence = float(prediction.get("confidence", 0))
    return [
        MetricRecord(
            metrics={
                "CasosAnalizados": (1, COUNT),
                "LatenciaEndpointMs": (endpoint_latency_ms, MILLISECONDS),
                "Confianza": (round(confidence * 100, 2), PERCENT),
                "RevisionPrioritaria": (100 if prediction.get("requires_priority_review") else 0, PERCENT),
                "BajaConfianza": (100 if confidence < LOW_CONFIDENCE_THRESHOLD else 0, PERCENT),
            },
            properties={"CaseId": case_id},
        ),
        MetricRecord(
            metrics={"Predicciones": (1, COUNT)},
            dimensions={"ClasePredicha": str(prediction.get("predicted_class", "Desconocida"))},
        ),
    ]


def assessment_records(call_type: str, reply: dict, case_id: str) -> list[MetricRecord]:
    dimensions = {"TipoLlamada": call_type}
    properties = {"CaseId": case_id}
    if reply.get("error"):
        return [MetricRecord({"ErroresBedrock": (1, COUNT)}, dimensions, properties)]
    usage = reply.get("usage") or {}
    blocked = bool(reply.get("guardrail_blocked"))
    out_of_scope = not blocked and reply.get("text", "").strip() == OUT_OF_SCOPE_REPLY
    records = [
        MetricRecord(
            metrics={
                "LlamadasBedrock": (1, COUNT),
                "LatenciaBedrockMs": (reply.get("latency_ms", 0), MILLISECONDS),
                "TokensEntrada": (usage.get("inputTokens", 0), COUNT),
                "TokensSalida": (usage.get("outputTokens", 0), COUNT),
                "TokensCacheLeidos": (usage.get("cacheReadInputTokens", 0), COUNT),
                "TokensCacheEscritos": (usage.get("cacheWriteInputTokens", 0), COUNT),
                "CostoEstimadoUSD": (round(estimated_cost_usd(usage), 6), NONE),
                "RespuestasBloqueadas": (1 if blocked else 0, COUNT),
                "FueraDeAlcance": (1 if out_of_scope else 0, COUNT),
            },
            dimensions=dimensions,
            properties=properties,
        )
    ]
    if blocked:
        stage = GUARDRAIL_STAGE_OUTPUT if reply.get("guardrail_stage") == "output" else GUARDRAIL_STAGE_INPUT
        for topic in reply.get("blocked_topics") or [UNKNOWN_TOPIC]:
            records.append(
                MetricRecord(
                    metrics={"BloqueosGuardrail": (1, COUNT)},
                    dimensions={"Tema": topic, "Etapa": stage},
                    properties={**properties, "TipoLlamada": call_type},
                )
            )
    return records


def feedback_records(predicted_class: str, validated_class: str, status: str, case_id: str) -> list[MetricRecord]:
    agreed = predicted_class == validated_class
    records = [
        MetricRecord(
            metrics={
                "Validaciones": (1, COUNT),
                "ValidacionesNuevas": (1 if status == "recorded" else 0, COUNT),
                "Acuerdo": (100 if agreed else 0, PERCENT),
                "Correcciones": (0 if agreed else 1, COUNT),
            },
            properties={"CaseId": case_id, "ClasePredicha": predicted_class, "ClaseValidada": validated_class},
        )
    ]
    if not agreed:
        records.append(
            MetricRecord(
                metrics={"CorreccionesPorPar": (1, COUNT)},
                dimensions={"Correccion": f"{predicted_class} → {validated_class}"},
                properties={"CaseId": case_id},
            )
        )
    return records


def error_record(error_type: str, route: str) -> MetricRecord:
    return MetricRecord(
        metrics={"ErroresApi": (1, COUNT)},
        dimensions={"TipoError": error_type},
        properties={"Ruta": route},
    )


def analyze_latency_record(total_ms: float, case_id: str) -> MetricRecord:
    return MetricRecord(metrics={"LatenciaAnalisisTotalMs": (total_ms, MILLISECONDS)}, properties={"CaseId": case_id})
