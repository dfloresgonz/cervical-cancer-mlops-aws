from __future__ import annotations

import argparse
import copy
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "diagram.drawio"
OUTPUT_DIR = ROOT / "presentation"
DRAWIO_BIN = "/Applications/draw.io.app/Contents/MacOS/draw.io"
DIMMED_OPACITY = 30
ALWAYS_VISIBLE = {"0", "1", "aws-cloud"}

STEPS = [
    ("01-experimentacion-local", "Experimentación local y carga inicial", [
        "ext-box-lab", "ext-notebook", "ext-sync", "t1-s3-raw",
    ]),
    ("02-preprocesamiento", "Tier 1: datos y preprocesamiento", [
        "tier1-box", "t1-sm-proc", "t1-s3-proc",
    ]),
    ("03-entrenamiento", "Tier 2: entrenamiento, evaluación y compuertas clínicas", [
        "tier2-box", "t2-sm-train", "t2-cw-metrics", "t2-sm-eval", "t2-cond", "t2-fail", "t2-registry",
    ]),
    ("04-gobernanza", "Gobernanza: aviso por correo y aprobación humana", [
        "t2-eb-pipeline", "t2-lambda-notifier", "t2-sns", "ext-box-approver", "ext-approver",
    ]),
    ("05-despliegue", "Tier 4: despliegue por aprobación (blue/green)", [
        "tier4-box", "t4-eb", "t4-lambda-dep", "t4-endpoint", "t4-ddb-deploy",
    ]),
    ("06-backend-api", "Tier 6: backend API y orquestación clínica", [
        "tier6-box", "t6-apigw", "t6-lambda-api", "t6-s3-inbox", "t6-cw-dashboard", "ext-box-medico", "ext-doctor",
        "ext-streamlit",
    ]),
    ("07-asistente-bedrock", "Tier 5: asistente clínico y guardrails (Bedrock)", [
        "tier5-box", "t5-bedrock", "t5-guardrail",
    ]),
    ("08-reentrenamiento", "Tier 3: reentrenamiento por umbral de validaciones", [
        "tier3-box", "t3-ddb", "t3-lambda-trig",
    ]),
    ("09-ingesta-hospital", "Ingesta productiva propuesta (hospital / PACS)", [
        "ext-box-hospital", "ext-pacs", "ext-datasync", "ext-transfer", "ext-sgw",
    ]),
    ("10-transversales", "Servicios transversales: seguridad, cifrado y auditoría", [
        "cross-box", "cross-iam", "cross-secrets", "cross-kms", "cross-alarms", "cross-cdk",
        "cross-waf", "cross-guardduty", "cross-cloudtrail",
    ]),
]

EDGE_STEP_OVERRIDES = {"e-lapi-s3raw": 7}


def vertex_steps() -> dict[str, int]:
    return {cell_id: index for index, (_, _, cells) in enumerate(STEPS) for cell_id in cells}


def edge_step(cell: ET.Element, steps: dict[str, int]) -> int:
    if cell.get("id") in EDGE_STEP_OVERRIDES:
        return EDGE_STEP_OVERRIDES[cell.get("id")]
    return max(steps[cell.get("source")], steps[cell.get("target")])


def cell_steps(root: ET.Element) -> dict[str, int]:
    steps = vertex_steps()
    cells = [cell for cell in root.iter("mxCell") if cell.get("id") not in ALWAYS_VISIBLE]
    missing = [cell.get("id") for cell in cells if cell.get("vertex") and cell.get("id") not in steps]
    if missing:
        raise SystemExit(f"Celdas sin paso asignado: {missing}")
    for cell in cells:
        if cell.get("edge"):
            steps[cell.get("id")] = edge_step(cell, steps)
    return steps


def with_opacity(style: str, opacity: int) -> str:
    parts = [part for part in style.split(";") if part and not part.split("=")[0] in ("opacity", "textOpacity")]
    return ";".join(parts + [f"opacity={opacity}", f"textOpacity={opacity}"]) + ";"


def frame(diagram: ET.Element, steps: dict[str, int], current: int | None, name: str) -> ET.Element:
    page = copy.deepcopy(diagram)
    page.set("name", name)
    page.set("id", f"step-{current if current is not None else 'final'}")
    for cell in page.iter("mxCell"):
        step = steps.get(cell.get("id"))
        if step is None or current is None:
            continue
        if step > current:
            cell.set("style", with_opacity(cell.get("style", ""), 0))
        elif step < current:
            cell.set("style", with_opacity(cell.get("style", ""), DIMMED_OPACITY))
    return page


def build() -> list[tuple[str, str]]:
    tree = ET.parse(SOURCE)
    diagram = tree.getroot().find("diagram")
    steps = cell_steps(diagram)
    mxfile = ET.Element("mxfile", tree.getroot().attrib)
    pages = []
    for index, (slug, title, _) in enumerate(STEPS):
        mxfile.append(frame(diagram, steps, index, f"{index + 1}. {title}"))
        pages.append((slug, title))
    mxfile.append(frame(diagram, steps, None, "Arquitectura completa"))
    pages.append(("11-arquitectura-completa", "Arquitectura completa"))
    OUTPUT_DIR.mkdir(exist_ok=True)
    ET.ElementTree(mxfile).write(OUTPUT_DIR / "diagram_por_pasos.drawio", encoding="utf-8", xml_declaration=False)
    return pages


def render(pages: list[tuple[str, str]], scale: int) -> None:
    if not Path(DRAWIO_BIN).exists() and shutil.which("drawio") is None:
        raise SystemExit("No se encontró draw.io para exportar los PNG")
    binary = DRAWIO_BIN if Path(DRAWIO_BIN).exists() else shutil.which("drawio")
    images = OUTPUT_DIR / "diagram_steps"
    images.mkdir(exist_ok=True)
    for index, (slug, _) in enumerate(pages):
        subprocess.run(
            [binary, "-x", "-f", "png", "-s", str(scale), "-p", str(index + 1),
             "-o", str(images / f"{slug}.png"), str(OUTPUT_DIR / "diagram_por_pasos.drawio")],
            check=True,
            capture_output=True,
        )
        print(f"{slug}.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-png", action="store_true")
    parser.add_argument("--scale", type=int, default=2)
    args = parser.parse_args()
    pages = build()
    if not args.no_png:
        render(pages, args.scale)


if __name__ == "__main__":
    main()
