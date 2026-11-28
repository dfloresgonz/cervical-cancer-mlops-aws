from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Iterable

import boto3
from botocore.config import Config

from agent.prompts import INITIAL_ASSESSMENT_INSTRUCTION, case_context, system_blocks
from common.constants import (
    BEDROCK_MODEL_ID,
    BEDROCK_THINKING,
    CHAT_MAX_TOKENS,
    INITIAL_ASSESSMENT_MAX_TOKENS,
)

GUARDRAIL_INTERVENED = "guardrail_intervened"
MAX_HISTORY_TURNS = 20
MAX_USER_MESSAGE_CHARS = 2000
BEDROCK_CLIENT_CONFIG = Config(read_timeout=22, connect_timeout=3, retries={"total_max_attempts": 1})


@dataclass(frozen=True)
class AgentReply:
    text: str
    guardrail_blocked: bool
    stop_reason: str
    model_id: str
    latency_ms: int
    usage: dict = field(default_factory=dict)
    blocked_topics: list[str] = field(default_factory=list)
    guardrail_stage: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _text(message: dict) -> str:
    return "".join(block.get("text", "") for block in message.get("content", []))


def _section_topics(entries: dict) -> list[str]:
    topics = []
    for value in entries.values():
        for assessment in value if isinstance(value, list) else [value]:
            for topic in assessment.get("topicPolicy", {}).get("topics", []):
                if topic.get("action") == "BLOCKED" and topic.get("name") not in topics:
                    topics.append(topic["name"])
    return topics


def _blocked_topics(response: dict) -> list[str]:
    assessments = response.get("trace", {}).get("guardrail", {})
    topics = []
    for section in ("inputAssessment", "outputAssessments"):
        topics += [topic for topic in _section_topics(assessments.get(section, {})) if topic not in topics]
    return topics


def _guardrail_stage(response: dict) -> str | None:
    if response.get("stopReason") != GUARDRAIL_INTERVENED:
        return None
    assessments = response.get("trace", {}).get("guardrail", {})
    if _section_topics(assessments.get("inputAssessment", {})):
        return "input"
    if _section_topics(assessments.get("outputAssessments", {})):
        return "output"
    return "output" if response.get("usage", {}).get("outputTokens", 0) else "input"


def sanitize_history(history: Iterable[dict] | None) -> list[dict]:
    turns = []
    for entry in history or []:
        role = entry.get("role")
        text = str(entry.get("text", "")).strip()
        if entry.get("guardrail_blocked"):
            if role == "assistant" and turns and turns[-1]["role"] == "user":
                turns.pop()
            continue
        if role not in ("user", "assistant") or not text:
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1]["text"] = f"{turns[-1]['text']}\n\n{text}"
        else:
            turns.append({"role": role, "text": text})
    turns = turns[-MAX_HISTORY_TURNS:]
    while turns and turns[0]["role"] != "assistant":
        turns.pop(0)
    while turns and turns[-1]["role"] != "assistant":
        turns.pop()
    return turns


class ClinicalAgent:
    def __init__(
        self,
        guardrail_id: str,
        guardrail_version: str,
        model_id: str = BEDROCK_MODEL_ID,
        client=None,
    ) -> None:
        self.guardrail_id = guardrail_id
        self.guardrail_version = guardrail_version
        self.model_id = model_id
        self.client = client or boto3.client("bedrock-runtime", config=BEDROCK_CLIENT_CONFIG)

    def _converse(self, messages: list[dict], max_tokens: int) -> AgentReply:
        started = time.perf_counter()
        response = self.client.converse(
            modelId=self.model_id,
            system=system_blocks(),
            messages=messages,
            inferenceConfig={"maxTokens": max_tokens},
            additionalModelRequestFields={"thinking": dict(BEDROCK_THINKING)},
            guardrailConfig={
                "guardrailIdentifier": self.guardrail_id,
                "guardrailVersion": self.guardrail_version,
                "trace": "enabled",
            },
        )
        stop_reason = response.get("stopReason", "")
        return AgentReply(
            text=_text(response.get("output", {}).get("message", {})).strip(),
            guardrail_blocked=stop_reason == GUARDRAIL_INTERVENED,
            stop_reason=stop_reason,
            model_id=self.model_id,
            latency_ms=int((time.perf_counter() - started) * 1000),
            usage=dict(response.get("usage", {})),
            blocked_topics=_blocked_topics(response),
            guardrail_stage=_guardrail_stage(response),
        )

    def _opening_message(self, prediction: dict, case: dict | None, guard_instruction: bool) -> dict:
        instruction = (
            {"guardContent": {"text": {"text": INITIAL_ASSESSMENT_INSTRUCTION}}}
            if guard_instruction
            else {"text": INITIAL_ASSESSMENT_INSTRUCTION}
        )
        return {"role": "user", "content": [{"text": case_context(prediction, case)}, instruction]}

    def generate_initial_assessment(self, prediction: dict, case: dict | None = None) -> AgentReply:
        return self._converse([self._opening_message(prediction, case, True)], INITIAL_ASSESSMENT_MAX_TOKENS)

    def chat_turn(
        self, prediction: dict, history: Iterable[dict] | None, user_message: str, case: dict | None = None
    ) -> AgentReply:
        question = user_message.strip()
        if not question:
            raise ValueError("El mensaje del usuario está vacío")
        if len(question) > MAX_USER_MESSAGE_CHARS:
            raise ValueError(f"El mensaje supera {MAX_USER_MESSAGE_CHARS} caracteres")
        messages = [self._opening_message(prediction, case, False)]
        turns = sanitize_history(history)
        if not turns:
            turns = [{"role": "assistant", "text": "Informe inicial no disponible."}]
        messages.extend({"role": turn["role"], "content": [{"text": turn["text"]}]} for turn in turns)
        messages.append({"role": "user", "content": [{"guardContent": {"text": {"text": question}}}]})
        return self._converse(messages, CHAT_MAX_TOKENS)
