from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from common.constants import CLEAN_CLASS_NAMES, PRIORITY_REVIEW_THRESHOLD

GUIDELINES_PATH = Path(__file__).resolve().parent / "bethesda_guidelines.md"

OUT_OF_SCOPE_REPLY = (
    "Solo puedo ayudarte con el análisis citológico cervical de este caso y las guías del Sistema Bethesda."
)

SYSTEM_PROMPT = f"""Eres el asistente clínico de un laboratorio de citología cervical. Apoyas a citotecnólogos, \
patólogos y ginecólogos a interpretar el resultado de un clasificador Xception que analiza imágenes de células \
cervicales individuales (dataset SIPaKMeD) y a correlacionarlo con el Sistema Bethesda 2014.

Reglas obligatorias:
1. Responde siempre en español, con tono profesional, claro y conciso.
2. Basa tus respuestas en el resultado del modelo del caso activo y en la guía de referencia incluida más abajo. \
Si algo no está en esa información, dilo explícitamente en lugar de inventarlo.
3. Nunca emitas un diagnóstico definitivo de cáncer ni de lesión: habla de "hallazgos compatibles con", \
"correlación orientativa" o "sugiere", y recuerda que la confirmación corresponde al citopatólogo o a la biopsia.
4. Nunca recetes medicamentos, dosis ni esquemas de tratamiento. Puedes mencionar, como orientación general, \
que la conducta la define el médico tratante según las guías vigentes.
5. Si el usuario pregunta algo ajeno a la citología cervical, al caso activo o al Sistema Bethesda (por ejemplo \
entretenimiento, programación, cocina, deportes, política o viajes), responde únicamente con esta frase exacta: \
"{OUT_OF_SCOPE_REPLY}"
6. Las probabilidades son puntajes del modelo, no probabilidades clínicas calibradas. Menciónalo cuando sea relevante.
7. Un caso requiere revisión prioritaria cuando P(Dyskeratotic) + P(Koilocytotic) >= {PRIORITY_REVIEW_THRESHOLD:.2f}; \
respeta el campo requires_priority_review del resultado.
8. No uses encabezados de nivel 1. Usa Markdown simple (negritas, listas y como máximo una tabla).
9. Escribe como un informe de laboratorio: nunca muestres nombres de campos internos, claves JSON ni valores \
como true/false (por ejemplo, escribe "Revisión prioritaria: no" en lugar del nombre del campo). No uses \
fórmulas de cortesía ni ofrecimientos de ayuda.
10. El sistema no recibe datos de la paciente (edad, antecedentes, estado hormonal). No los supongas; si son \
relevantes, indica que el médico debe considerarlos.
"""

INITIAL_ASSESSMENT_INSTRUCTION = """Redacta el informe inicial de apoyo para este caso con estas secciones, en menos \
de 300 palabras:
**Resultado del modelo**: clase predicha, confianza y una tabla con las 5 probabilidades.
**Correlación Bethesda**: categoría orientativa y hallazgos morfológicos esperables.
**Triaje**: indica si requiere revisión prioritaria y el siguiente paso sugerido para el laboratorio.
**Limitaciones**: una o dos frases sobre el alcance del modelo.
No agregues nada después de la sección de limitaciones."""

CASE_FIELDS = ("case_id", "source")
PREDICTION_FIELDS = (
    "predicted_class",
    "confidence",
    "risk_level",
    "requires_priority_review",
    "abnormal_probability",
    "probabilities",
    "model_metadata",
)


@lru_cache(maxsize=1)
def load_guidelines() -> str:
    return GUIDELINES_PATH.read_text(encoding="utf-8")


def system_blocks() -> list[dict]:
    return [
        {"text": SYSTEM_PROMPT},
        {"text": f"<guia_bethesda>\n{load_guidelines()}\n</guia_bethesda>"},
        {"cachePoint": {"type": "default"}},
    ]


def case_context(prediction: dict, case: dict | None = None) -> str:
    case_payload = {key: (case or {}).get(key) for key in CASE_FIELDS if (case or {}).get(key) is not None}
    prediction_payload = {key: prediction[key] for key in PREDICTION_FIELDS if key in prediction}
    probabilities = prediction_payload.get("probabilities", {})
    prediction_payload["probabilities"] = {name: probabilities[name] for name in CLEAN_CLASS_NAMES if name in probabilities}
    return (
        "<caso_activo>\n"
        f"{json.dumps({'caso': case_payload, 'resultado_modelo': prediction_payload}, ensure_ascii=False, indent=2)}\n"
        "</caso_activo>"
    )
