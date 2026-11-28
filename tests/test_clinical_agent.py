import json

import pytest

from agent import prompts
from agent.clinical_agent import GUARDRAIL_INTERVENED, ClinicalAgent, sanitize_history
from common.constants import BEDROCK_THINKING, CHAT_MAX_TOKENS, INITIAL_ASSESSMENT_MAX_TOKENS
from common.prediction import build_prediction

PREDICTION = build_prediction([0.62, 0.20, 0.10, 0.05, 0.03])
CASE = {"case_id": "LAB-101", "patient_age": 41, "source": "lab-inbox", "ground_truth": "Dyskeratotic"}


class FakeBedrock:
    def __init__(self, stop_reason="end_turn", text="Informe", trace=None):
        self.requests = []
        self.stop_reason = stop_reason
        self.text = text
        self.trace = trace or {}

    def converse(self, **kwargs):
        self.requests.append(kwargs)
        return {
            "stopReason": self.stop_reason,
            "output": {"message": {"role": "assistant", "content": [{"text": self.text}]}},
            "usage": {"inputTokens": 1500, "outputTokens": 200, "cacheReadInputTokens": 1300},
            "trace": self.trace,
        }


def make_agent(client):
    return ClinicalAgent("gr-id", "2", model_id="test-model", client=client)


def guarded_texts(messages):
    return [
        block["guardContent"]["text"]["text"]
        for message in messages
        for block in message["content"]
        if "guardContent" in block
    ]


def test_system_prompt_injects_guidelines_with_cache_point():
    blocks = prompts.system_blocks()
    assert blocks[-1] == {"cachePoint": {"type": "default"}}
    assert "Sistema Bethesda" in blocks[1]["text"]
    cached_chars = sum(len(block.get("text", "")) for block in blocks)
    assert cached_chars / 4 >= 1024


def test_initial_assessment_request_shape():
    client = FakeBedrock()
    reply = make_agent(client).generate_initial_assessment(PREDICTION, CASE)
    request = client.requests[0]
    assert request["modelId"] == "test-model"
    assert request["inferenceConfig"] == {"maxTokens": INITIAL_ASSESSMENT_MAX_TOKENS}
    assert request["additionalModelRequestFields"] == {"thinking": dict(BEDROCK_THINKING)}
    assert request["guardrailConfig"]["guardrailIdentifier"] == "gr-id"
    assert request["guardrailConfig"]["guardrailVersion"] == "2"
    assert request["system"] == prompts.system_blocks()
    assert guarded_texts(request["messages"]) == [prompts.INITIAL_ASSESSMENT_INSTRUCTION]
    assert not reply.guardrail_blocked
    assert reply.usage["cacheReadInputTokens"] == 1300


def test_case_context_never_leaks_ground_truth():
    client = FakeBedrock()
    make_agent(client).generate_initial_assessment(PREDICTION, CASE)
    context = client.requests[0]["messages"][0]["content"][0]["text"]
    payload = json.loads(context.removeprefix("<caso_activo>\n").removesuffix("\n</caso_activo>"))
    assert "ground_truth" not in json.dumps(client.requests[0]["messages"])
    assert payload["caso"] == {"case_id": "LAB-101", "source": "lab-inbox"}
    assert payload["resultado_modelo"]["probabilities"]["Dyskeratotic"] == 0.62


def test_chat_turn_guards_only_the_new_question():
    client = FakeBedrock()
    history = [
        {"role": "assistant", "text": "Informe inicial con alto riesgo"},
        {"role": "user", "text": "¿Qué es LSIL?"},
        {"role": "assistant", "text": "LSIL es..."},
    ]
    make_agent(client).chat_turn(PREDICTION, history, "¿Y HSIL?", CASE)
    request = client.requests[0]
    roles = [message["role"] for message in request["messages"]]
    assert roles == ["user", "assistant", "user", "assistant", "user"]
    assert guarded_texts(request["messages"]) == ["¿Y HSIL?"]
    assert request["inferenceConfig"] == {"maxTokens": CHAT_MAX_TOKENS}


def test_guardrail_intervention_is_flagged_with_topics():
    trace = {
        "guardrail": {
            "inputAssessment": {
                "gr-id": {"topicPolicy": {"topics": [{"name": "CookingAndFoodRecipes", "action": "BLOCKED"}]}}
            }
        }
    }
    client = FakeBedrock(stop_reason=GUARDRAIL_INTERVENED, text="Solicitud bloqueada", trace=trace)
    reply = make_agent(client).chat_turn(PREDICTION, [{"role": "assistant", "text": "Informe"}], "Receta de hamburguesa")
    assert reply.guardrail_blocked
    assert reply.blocked_topics == ["CookingAndFoodRecipes"]


def test_sanitize_history_drops_blocked_exchanges_and_keeps_alternation():
    history = [
        {"role": "assistant", "text": "Informe"},
        {"role": "user", "text": "Receta de hamburguesa"},
        {"role": "assistant", "text": "Solicitud bloqueada", "guardrail_blocked": True},
        {"role": "user", "text": "¿Qué es ASC-H?"},
        {"role": "assistant", "text": "ASC-H es..."},
        {"role": "system", "text": "ignorar"},
        {"role": "user", "text": "pregunta sin respuesta"},
    ]
    turns = sanitize_history(history)
    assert [turn["role"] for turn in turns] == ["assistant", "user", "assistant"]
    assert all("hamburguesa" not in turn["text"] for turn in turns)


def test_empty_history_still_produces_valid_conversation():
    client = FakeBedrock()
    make_agent(client).chat_turn(PREDICTION, None, "¿Qué significa NILM?")
    roles = [message["role"] for message in client.requests[0]["messages"]]
    assert roles == ["user", "assistant", "user"]


@pytest.mark.parametrize("message", ["", "   ", "x" * 2001])
def test_invalid_user_messages_are_rejected(message):
    with pytest.raises(ValueError):
        make_agent(FakeBedrock()).chat_turn(PREDICTION, [], message)
