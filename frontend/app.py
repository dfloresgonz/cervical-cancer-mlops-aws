from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
CDK_OUTPUTS_PATH = REPO_ROOT / "infra" / "cdk-outputs.json"
CLASS_NAMES = ("Dyskeratotic", "Koilocytotic", "Metaplastic", "Parabasal", "Superficial-Intermediate")
HIGH_RISK_CLASSES = ("Dyskeratotic", "Koilocytotic")
CLASS_LABELS_ES = {
    "Dyskeratotic": "Disqueratósica",
    "Koilocytotic": "Coilocítica",
    "Metaplastic": "Metaplásica",
    "Parabasal": "Parabasal",
    "Superficial-Intermediate": "Superficial-Intermedia",
}
REQUEST_TIMEOUT_SECONDS = 35
PATHOLOGIST_ID = "DR-01"
PAGE_STYLE = """
<style>
[data-testid="stDecoration"], [data-testid="stToolbar"], [data-testid="stHeader"], footer,
[data-testid="stHeaderActionElements"] {display: none;}
.block-container {padding-top: 1.5rem;}
div.st-key-inbox {max-height: calc(100vh - 9rem) !important; overflow-y: auto !important; flex-wrap: nowrap !important;
  padding-right: 0.5rem; scrollbar-width: thin;}
.st-key-inbox [data-testid="stImage"] img {aspect-ratio: 1; object-fit: cover; border-radius: 4px;}
.skeleton {display: grid; grid-template-columns: 2fr 3fr; gap: 2rem;}
.skeleton .block {background: #e9edf1; border-radius: 6px; margin-bottom: 0.9rem;
  background-image: linear-gradient(90deg, #e9edf1 0, #f5f7f9 40%, #e9edf1 80%);
  background-size: 200% 100%; animation: shimmer 1.4s linear infinite;}
@keyframes shimmer {to {background-position: -200% 0;}}
@media (prefers-reduced-motion: reduce) {.skeleton .block {animation: none;}}
</style>
"""
SKELETON_HTML = """
<div class="skeleton" role="status" aria-label="Analizando la muestra">
  <div>
    <div class="block" style="aspect-ratio: 1"></div>
    <div class="block" style="height: 3rem"></div>
    <div class="block" style="height: 1rem; width: 60%"></div>
    <div class="block" style="height: 9rem"></div>
  </div>
  <div>
    <div class="block" style="height: 1.4rem; width: 30%"></div>
    <div class="block" style="height: 1rem"></div>
    <div class="block" style="height: 1rem; width: 92%"></div>
    <div class="block" style="height: 8rem"></div>
    <div class="block" style="height: 1rem; width: 85%"></div>
    <div class="block" style="height: 1rem; width: 70%"></div>
    <div class="block" style="height: 6rem"></div>
  </div>
</div>
"""


def resolve_api_url() -> str:
    url = os.environ.get("CLINICAL_API_URL")
    if not url and CDK_OUTPUTS_PATH.exists():
        outputs = json.loads(CDK_OUTPUTS_PATH.read_text(encoding="utf-8"))
        url = next(iter(outputs.values()), {}).get("ClinicalApiUrl")
    if not url:
        st.error("Define CLINICAL_API_URL con la URL de la API clínica (salida ClinicalApiUrl de CDK).")
        st.stop()
    return url.rstrip("/")


API_URL = resolve_api_url()


class ApiError(RuntimeError):
    pass


def api(method: str, path: str, payload: dict | None = None) -> dict:
    try:
        response = requests.request(method, f"{API_URL}{path}", json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.RequestException as error:
        raise ApiError(f"No se pudo contactar la API: {error}") from error
    body = response.json() if response.content else {}
    if response.status_code >= 400:
        raise ApiError(body.get("error", f"Error HTTP {response.status_code}"))
    return body


@st.cache_data(ttl=240, show_spinner=False)
def load_inbox() -> list[dict]:
    return api("GET", "/lab-inbox")["samples"]


def init_state() -> None:
    defaults = {"analysis": None, "chat": [], "feedback": None, "pending": None, "inbox_error": None}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def request_analysis(case_id: str, s3_uri: str) -> None:
    st.session_state.pending = {"case_id": case_id, "s3_uri": s3_uri}
    st.session_state.inbox_error = None


def analyze(case_id: str, s3_uri: str) -> None:
    try:
        analysis = api("POST", "/analyze", {"case_id": case_id, "s3_uri": s3_uri})
    except ApiError as error:
        st.session_state.inbox_error = f"No se pudo analizar {case_id}: {error}"
        return
    assessment = analysis["assessment"]
    st.session_state.analysis = analysis
    st.session_state.feedback = None
    st.session_state.chat = [
        {
            "role": "assistant",
            "text": assessment.get("text") or assessment.get("error", "Sin informe"),
            "guardrail_blocked": assessment.get("guardrail_blocked", False),
        }
    ]


def render_header() -> None:
    st.markdown("### Citología cervical")
    st.caption(f"Herramienta de apoyo a la lectura. No sustituye el diagnóstico del patólogo. · Sesión: {PATHOLOGIST_ID}")


def sample_button_label(case_id: str) -> str:
    pending = st.session_state.pending
    analysis = st.session_state.analysis
    if pending is not None and pending["case_id"] == case_id:
        return "Analizando..."
    if pending is None and analysis and analysis["case"]["case_id"] == case_id:
        return "En pantalla"
    return "Analizar"


def render_inbox() -> None:
    st.markdown("#### Bandeja de laboratorio")
    try:
        samples = load_inbox()
    except ApiError as error:
        st.error(str(error))
        return
    if not samples:
        st.info("La bandeja está vacía. Ejecuta scripts/sync_dataset_to_s3.py --populate-lab-inbox.")
    st.caption(f"{len(samples)} muestras recibidas")
    with st.container(key="inbox"):
        for sample in samples:
            label = sample_button_label(sample["case_id"])
            with st.container(border=True):
                thumbnail, details = st.columns([1, 1], vertical_alignment="center")
                thumbnail.image(sample["image_url"], use_container_width=True)
                with details:
                    st.markdown(f"**{sample['case_id']}**")
                    st.button(
                        label,
                        key=f"analyze-{sample['case_id']}",
                        use_container_width=True,
                        disabled=st.session_state.pending is not None or label == "En pantalla",
                        on_click=request_analysis,
                        args=(sample["case_id"], sample["s3_uri"]),
                    )


def render_loading(case_id: str) -> None:
    st.markdown(f"#### Analizando {case_id}")
    st.caption("Clasificando la célula y redactando el informe inicial. Suele tardar unos segundos.")
    st.markdown(SKELETON_HTML, unsafe_allow_html=True)


def render_empty() -> None:
    st.markdown("#### Sin muestra seleccionada")
    st.caption("Elige una muestra de la bandeja para ver la clasificación, el informe y validarla.")


def render_case(analysis: dict) -> None:
    viewer, chat = st.columns([2, 3], gap="large")
    with viewer:
        render_viewer(analysis)
    with chat:
        render_chat(analysis)
    st.divider()
    render_hitl(analysis)


def risk_banner(prediction: dict) -> None:
    high_risk = prediction["predicted_class"] in HIGH_RISK_CLASSES or prediction["requires_priority_review"]
    abnormal = prediction["abnormal_probability"]
    if high_risk:
        st.error(f"**Anormal** · revisión prioritaria · P(anormal) {abnormal:.1%}")
    else:
        st.info(f"**Normal / benigno** · lectura habitual · P(anormal) {abnormal:.1%}")


def probability_chart(prediction: dict) -> alt.Chart:
    frame = pd.DataFrame(
        {
            "Clase": [CLASS_LABELS_ES[name] for name in CLASS_NAMES],
            "Probabilidad": [prediction["probabilities"][name] for name in CLASS_NAMES],
            "Grupo": ["Anormal" if name in HIGH_RISK_CLASSES else "Normal / benigno" for name in CLASS_NAMES],
        }
    )
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("Probabilidad:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None),
            y=alt.Y("Clase:N", sort=None, title=None, axis=alt.Axis(labelLimit=200, labelOverlap=False)),
            color=alt.Color(
                "Grupo:N",
                scale=alt.Scale(domain=["Anormal", "Normal / benigno"], range=["#c0392b", "#2e86c1"]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Clase", alt.Tooltip("Probabilidad:Q", format=".2%")],
        )
        .properties(height=200)
    )


def render_viewer(analysis: dict) -> None:
    prediction = analysis["prediction"]
    case = analysis["case"]
    st.markdown(f"#### {case['case_id']}")
    st.image(analysis["image_url"], use_container_width=True)
    risk_banner(prediction)
    st.markdown(
        f"Clase predicha: **{CLASS_LABELS_ES[prediction['predicted_class']]}** "
        f"(confianza {prediction['confidence']:.1%})"
    )
    st.altair_chart(probability_chart(prediction), use_container_width=True)


def render_chat(analysis: dict) -> None:
    st.markdown("#### Consulta")
    messages = st.container(height=520)
    for message in st.session_state.chat:
        with messages.chat_message(message["role"]):
            if message.get("guardrail_blocked") and message["role"] == "assistant":
                st.warning(message["text"])
            else:
                st.markdown(message["text"])
    question = st.chat_input("Escribe una pregunta sobre el caso")
    if not question:
        return
    history = list(st.session_state.chat)
    st.session_state.chat.append({"role": "user", "text": question})
    payload = {
        "case_id": analysis["case"]["case_id"],
        "prediction_context": {"probabilities": analysis["prediction"]["probabilities"]},
        "conversation_history": history,
        "user_message": question,
    }
    with st.spinner("Generando respuesta..."):
        try:
            reply = api("POST", "/chat", payload)["reply"]
        except ApiError as error:
            reply = {"text": str(error), "guardrail_blocked": False}
    blocked = reply.get("guardrail_blocked", False)
    if blocked:
        st.session_state.chat[-1]["guardrail_blocked"] = True
    st.session_state.chat.append(
        {"role": "assistant", "text": reply.get("text") or reply.get("error", ""), "guardrail_blocked": blocked}
    )
    st.rerun()


def send_feedback(analysis: dict, validated_class: str) -> None:
    try:
        st.session_state.feedback = api(
            "POST",
            "/feedback",
            {
                "case_id": analysis["case"]["case_id"],
                "s3_uri": analysis["s3_uri"],
                "predicted_class": analysis["prediction"]["predicted_class"],
                "validated_class": validated_class,
                "pathologist_id": PATHOLOGIST_ID,
            },
        )
    except ApiError as error:
        st.error(str(error))


def render_retrain_progress() -> None:
    try:
        status = api("GET", "/retrain-status")
    except ApiError as error:
        st.error(str(error))
        return
    count = int(status.get("validated_images_count") or 0)
    threshold = int(status.get("retrain_threshold") or 5)
    st.progress(min(count / threshold, 1.0), text=f"Validaciones para el próximo reentrenamiento: {count} de {threshold}")
    arn = status.get("last_pipeline_execution_arn")
    if arn:
        execution_status = status.get("pipeline_execution_status", "Unknown")
        label = {"Executing": "en curso", "Succeeded": "completado", "Failed": "fallido", "Stopped": "detenido"}
        st.caption(f"Último reentrenamiento: {label.get(execution_status, execution_status)} · {arn.rsplit('/', 1)[-1]}")


def render_hitl(analysis: dict) -> None:
    st.markdown("#### Validación")
    predicted = analysis["prediction"]["predicted_class"]
    left, middle, right = st.columns([1, 1, 2])
    left.text_input("Patólogo", value=PATHOLOGIST_ID, disabled=True)
    with middle:
        st.write("")
        st.write("")
        if st.button(f"Confirmar {CLASS_LABELS_ES[predicted]}", type="primary", use_container_width=True):
            send_feedback(analysis, predicted)
    with right:
        options = [name for name in CLASS_NAMES if name != predicted]
        corrected = st.selectbox("Corregir clase", options, format_func=CLASS_LABELS_ES.get)
        if st.button("Guardar corrección", use_container_width=True):
            send_feedback(analysis, corrected)
    feedback = st.session_state.feedback
    if feedback:
        kind = "Corrección" if feedback["is_correction"] else "Confirmación"
        if feedback["status"] == "updated":
            st.info(f"{feedback['case_id']} ya estaba validada: se actualizó la clase sin sumar al contador.")
        else:
            st.success(f"{kind} registrada para {feedback['case_id']}.")
    render_retrain_progress()
    if st.button("Actualizar estado del reentrenamiento"):
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="Citología cervical", layout="wide")
    st.markdown(PAGE_STYLE, unsafe_allow_html=True)
    init_state()
    render_header()
    inbox, workspace = st.columns([1, 3], gap="large")
    with inbox:
        render_inbox()
    with workspace:
        pending = st.session_state.pending
        if st.session_state.inbox_error:
            st.error(st.session_state.inbox_error)
        if pending is not None:
            render_loading(pending["case_id"])
            analyze(pending["case_id"], pending["s3_uri"])
            st.session_state.pending = None
            st.rerun()
        elif st.session_state.analysis:
            render_case(st.session_state.analysis)
        else:
            render_empty()


main()
