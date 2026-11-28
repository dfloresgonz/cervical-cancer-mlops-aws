import json

import pytest

from agent.clinical_agent import _guardrail_stage
from agent.prompts import OUT_OF_SCOPE_REPLY
from api.metrics import (
    CALL_TYPE_CHAT,
    CALL_TYPE_INITIAL,
    MetricsRecorder,
    assessment_records,
    estimated_cost_usd,
    feedback_records,
    prediction_records,
)
from common.constants import CLINICAL_METRICS_NAMESPACE

USAGE = {"inputTokens": 1000, "outputTokens": 500, "cacheReadInputTokens": 3000, "cacheWriteInputTokens": 0}


def emitted(*records):
    lines = []
    MetricsRecorder(writer=lines.append).emit(*records)
    return [json.loads(line) for line in lines]


def metric_names(document):
    return [metric["Name"] for metric in document["_aws"]["CloudWatchMetrics"][0]["Metrics"]]


def test_emf_document_has_namespace_dimensions_and_values():
    document = emitted(*prediction_records({"predicted_class": "Parabasal", "confidence": 0.55}, 412.5, "LAB-104"))[1]
    definition = document["_aws"]["CloudWatchMetrics"][0]
    assert definition["Namespace"] == CLINICAL_METRICS_NAMESPACE
    assert definition["Dimensions"] == [["ClasePredicha"]]
    assert document["ClasePredicha"] == "Parabasal"
    assert document["Predicciones"] == 1


def test_prediction_flags_low_confidence_and_priority():
    case = emitted(*prediction_records(
        {"predicted_class": "Metaplastic", "confidence": 0.55, "requires_priority_review": True}, 400, "LAB-103"))[0]
    assert case["BajaConfianza"] == 100
    assert case["RevisionPrioritaria"] == 100
    assert case["LatenciaEndpointMs"] == 400
    assert case["CaseId"] == "LAB-103"
    assert case["_aws"]["CloudWatchMetrics"][0]["Dimensions"] == [[]]


def test_cost_uses_list_prices_per_million_tokens():
    assert estimated_cost_usd(USAGE) == pytest.approx((1000 * 3 + 500 * 15 + 3000 * 0.30) / 1_000_000)


def test_answered_call_records_tokens_cost_and_no_block():
    reply = {"text": "Informe", "guardrail_blocked": False, "latency_ms": 6100, "usage": USAGE}
    documents = emitted(*assessment_records(CALL_TYPE_INITIAL, reply, "LAB-101"))
    assert len(documents) == 1
    document = documents[0]
    assert document["TipoLlamada"] == CALL_TYPE_INITIAL
    assert document["TokensCacheLeidos"] == 3000
    assert document["CostoEstimadoUSD"] == pytest.approx(estimated_cost_usd(USAGE))
    assert document["RespuestasBloqueadas"] == 0
    assert document["FueraDeAlcance"] == 0


def test_guardrail_block_records_each_topic_with_stage():
    reply = {"text": "Bloqueado", "guardrail_blocked": True, "guardrail_stage": "input",
             "blocked_topics": ["DefinitiveMedicalDiagnosis"], "usage": {}}
    documents = emitted(*assessment_records(CALL_TYPE_CHAT, reply, "LAB-101"))
    assert documents[0]["RespuestasBloqueadas"] == 1
    assert documents[1]["BloqueosGuardrail"] == 1
    assert documents[1]["Tema"] == "DefinitiveMedicalDiagnosis"
    assert documents[1]["Etapa"] == "Entrada"
    assert sorted(documents[1]["_aws"]["CloudWatchMetrics"][0]["Dimensions"][0]) == ["Etapa", "Tema"]


def test_out_of_scope_reply_is_counted():
    reply = {"text": OUT_OF_SCOPE_REPLY, "guardrail_blocked": False, "usage": USAGE}
    assert emitted(*assessment_records(CALL_TYPE_CHAT, reply, "LAB-101"))[0]["FueraDeAlcance"] == 1


def test_bedrock_error_only_counts_the_error():
    documents = emitted(*assessment_records(CALL_TYPE_INITIAL, {"error": "no disponible"}, "LAB-101"))
    assert len(documents) == 1
    assert metric_names(documents[0]) == ["ErroresBedrock"]


def test_feedback_agreement_and_correction_pair():
    confirmed = emitted(*feedback_records("Parabasal", "Parabasal", "recorded", "LAB-104"))
    assert len(confirmed) == 1
    assert confirmed[0]["Acuerdo"] == 100
    assert confirmed[0]["ValidacionesNuevas"] == 1
    corrected = emitted(*feedback_records("Superficial-Intermediate", "Parabasal", "updated", "LAB-104"))
    assert corrected[0]["Acuerdo"] == 0
    assert corrected[0]["ValidacionesNuevas"] == 0
    assert corrected[1]["Correccion"] == "Superficial-Intermediate → Parabasal"


@pytest.mark.parametrize(
    "response, stage",
    [
        ({"stopReason": "end_turn"}, None),
        ({"stopReason": "guardrail_intervened", "trace": {"guardrail": {"inputAssessment": {"g": {
            "topicPolicy": {"topics": [{"name": "CookingAndFoodRecipes", "action": "BLOCKED"}]}}}}}}, "input"),
        ({"stopReason": "guardrail_intervened", "trace": {"guardrail": {"outputAssessments": {"g": [{
            "topicPolicy": {"topics": [{"name": "Politics", "action": "BLOCKED"}]}}]}}}}, "output"),
        ({"stopReason": "guardrail_intervened", "usage": {"outputTokens": 0}}, "input"),
    ],
)
def test_guardrail_stage_from_trace(response, stage):
    assert _guardrail_stage(response) == stage
