from __future__ import annotations

import json
import os
from dataclasses import dataclass
from urllib.parse import urlparse

import boto3

from common.constants import (
    ENV_NAME,
    PROJECT_PREFIX,
    MODEL_PACKAGE_GROUP_NAME,
    PIPELINE_NAME,
    REVIEWER_PROFILE_NAME,
    STUDIO_DOMAIN_NAME,
)

NOTIFIED_STATUSES = ("Succeeded", "Failed")
THRESHOLD_PARAMETERS = {
    "accuracy": "MinAccuracyThreshold",
    "dyskeratotic_recall": "MinDyskeratoticRecallThreshold",
    "koilocytotic_recall": "MinKoilocytoticRecallThreshold",
}
METRIC_LABELS = (
    ("accuracy", "Accuracy"),
    ("dyskeratotic_recall", "Recall Dyskeratotic"),
    ("koilocytotic_recall", "Recall Koilocytotic"),
    ("abnormal_to_normal_false_negatives", "FN anormal → normal"),
)
SUBJECT_LIMIT = 100


@dataclass(frozen=True)
class Notification:
    subject: str
    message: str


def execution_id(execution_arn: str) -> str:
    return execution_arn.rsplit("/", 1)[-1]


def summarize_report(report: dict) -> dict:
    gates = report["clinical_safety_gates"]
    return {
        "accuracy": report["classification_metrics"]["accuracy"]["value"],
        "dyskeratotic_recall": gates["dyskeratotic_recall"],
        "koilocytotic_recall": gates["koilocytotic_recall"],
        "abnormal_to_normal_false_negatives": gates["abnormal_to_normal_false_negatives"],
    }


def format_value(key: str, value) -> str:
    return str(int(value)) if key == "abnormal_to_normal_false_negatives" else f"{value:.4f}"


def format_delta(key: str, value, reference) -> str:
    delta = value - reference
    if key == "abnormal_to_normal_false_negatives":
        return f"{int(delta):+d}"
    return f"{delta:+.4f}"


def metrics_table(metrics: dict, thresholds: dict, reference: dict | None, reference_version: int | None) -> str:
    lines = []
    for key, label in METRIC_LABELS:
        threshold = f"(umbral ≥ {thresholds[key]:.2f})" if key in thresholds else "(informativo)"
        line = f"  {label:<22}{format_value(key, metrics[key]):>8}  {threshold:<17}"
        if reference is not None:
            line += (
                f"  v{reference_version}: {format_value(key, reference[key])}"
                f" ({format_delta(key, metrics[key], reference[key])})"
            )
        lines.append(line.rstrip())
    return "\n".join(lines)


def pending_review_notification(
    version: int,
    status: str,
    exec_id: str,
    metrics: dict,
    thresholds: dict,
    reference: dict | None,
    reference_version: int | None,
) -> Notification:
    comparison = (
        f"Comparado con la última versión aprobada (v{reference_version})."
        if reference is not None
        else "No hay una versión aprobada previa con la que comparar."
    )
    message = "\n".join(
        [
            f"Hay una nueva versión del modelo esperando revisión clínica ({ENV_NAME}).",
            "",
            f"Versión: {version} ({status})",
            f"Grupo: {MODEL_PACKAGE_GROUP_NAME}",
            f"Ejecución del pipeline: {exec_id}",
            "",
            "Métricas en el set de test:",
            metrics_table(metrics, thresholds, reference, reference_version),
            "",
            comparison,
            "",
            "Cómo revisar:",
            f"  SageMaker AI → Domains → {STUDIO_DOMAIN_NAME} → User profiles → {REVIEWER_PROFILE_NAME}"
            " → Launch → Studio",
            f"  Models → Registered models → {MODEL_PACKAGE_GROUP_NAME} → versión {version}",
            "",
            "Aprobar despliega el endpoint (blue/green con rollback automático). Rechazar no despliega nada.",
        ]
    )
    return Notification(f"[{PROJECT_PREFIX}-{ENV_NAME}] Modelo v{version} pendiente de aprobación", message)


def failure_notification(exec_id: str, reason: str | None, failed_steps: list[tuple[str, str]]) -> Notification:
    gate_failed = any(name == "ClinicalSafetyGateFailed" for name, _ in failed_steps)
    lines = [
        f"La ejecución {exec_id} de {PIPELINE_NAME} falló ({ENV_NAME}).",
        "",
        "Resultado: el modelo no superó las compuertas clínicas y no se registró."
        if gate_failed
        else "Resultado: error técnico en un paso del pipeline; no se registró ningún modelo.",
        "",
        "Pasos fallidos:",
    ]
    lines += [f"  - {name}: {step_reason}" for name, step_reason in failed_steps] or ["  (sin detalle por paso)"]
    if reason:
        lines += ["", f"Motivo de la ejecución: {reason}"]
    lines += [
        "",
        f"Revisa los logs en SageMaker AI → Pipelines → {PIPELINE_NAME} → Executions.",
        "El endpoint en producción no cambia.",
    ]
    subject = "Modelo rechazado por compuertas clínicas" if gate_failed else "Pipeline fallido"
    return Notification(f"[{PROJECT_PREFIX}-{ENV_NAME}] {subject}: {exec_id}", "\n".join(lines))


class ReviewNotifier:
    def __init__(self, sagemaker_client, s3_client):
        self.sagemaker = sagemaker_client
        self.s3 = s3_client

    def steps(self, execution_arn: str) -> list[dict]:
        steps, token = [], None
        while True:
            kwargs = {"PipelineExecutionArn": execution_arn}
            if token:
                kwargs["NextToken"] = token
            page = self.sagemaker.list_pipeline_execution_steps(**kwargs)
            steps.extend(page.get("PipelineExecutionSteps", []))
            token = page.get("NextToken")
            if not token:
                return steps

    def thresholds(self, execution_arn: str) -> dict:
        parameters = self.sagemaker.list_pipeline_parameters_for_execution(PipelineExecutionArn=execution_arn)
        values = {item["Name"]: item["Value"] for item in parameters.get("PipelineParameters", [])}
        return {key: float(values[name]) for key, name in THRESHOLD_PARAMETERS.items() if name in values}

    def report_metrics(self, package: dict) -> dict:
        location = urlparse(package["ModelMetrics"]["ModelQuality"]["Statistics"]["S3Uri"])
        body = self.s3.get_object(Bucket=location.netloc, Key=location.path.lstrip("/"))["Body"].read()
        return summarize_report(json.loads(body))

    def latest_approved(self, exclude_arn: str) -> dict | None:
        summaries = self.sagemaker.list_model_packages(
            ModelPackageGroupName=MODEL_PACKAGE_GROUP_NAME,
            ModelApprovalStatus="Approved",
            SortBy="CreationTime",
            SortOrder="Descending",
            MaxResults=5,
        ).get("ModelPackageSummaryList", [])
        for summary in summaries:
            if summary["ModelPackageArn"] != exclude_arn:
                return self.sagemaker.describe_model_package(ModelPackageName=summary["ModelPackageArn"])
        return None

    def build(self, detail: dict) -> Notification | None:
        execution_arn = detail["pipelineExecutionArn"]
        exec_id = execution_id(execution_arn)
        status = detail.get("currentPipelineExecutionStatus")
        steps = self.steps(execution_arn)
        if status == "Failed":
            failed = [
                (step["StepName"], step.get("FailureReason", "sin motivo"))
                for step in steps
                if step.get("StepStatus") == "Failed"
            ]
            reason = self.sagemaker.describe_pipeline_execution(PipelineExecutionArn=execution_arn).get("FailureReason")
            return failure_notification(exec_id, reason, failed)
        package_arn = next(
            (step["Metadata"]["RegisterModel"]["Arn"] for step in steps if "RegisterModel" in step.get("Metadata", {})),
            None,
        )
        if package_arn is None:
            return None
        package = self.sagemaker.describe_model_package(ModelPackageName=package_arn)
        reference_package = self.latest_approved(package["ModelPackageArn"])
        return pending_review_notification(
            int(package["ModelPackageVersion"]),
            package["ModelApprovalStatus"],
            exec_id,
            self.report_metrics(package),
            self.thresholds(execution_arn),
            self.report_metrics(reference_package) if reference_package else None,
            int(reference_package["ModelPackageVersion"]) if reference_package else None,
        )


def handle_event(event: dict, notifier: ReviewNotifier, sns_client, topic_arn: str) -> dict:
    detail = event.get("detail", {})
    if detail.get("currentPipelineExecutionStatus") not in NOTIFIED_STATUSES or not detail.get("pipelineExecutionArn"):
        result = {"action": "skipped", "reason": f"estado {detail.get('currentPipelineExecutionStatus')}"}
    else:
        notification = notifier.build(detail)
        if notification is None:
            result = {"action": "skipped", "reason": "la ejecución no registró un modelo"}
        else:
            sns_client.publish(
                TopicArn=topic_arn,
                Subject=notification.subject[:SUBJECT_LIMIT],
                Message=notification.message,
            )
            result = {"action": "notified", "subject": notification.subject}
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def handler(event, context):
    return handle_event(
        event,
        ReviewNotifier(boto3.client("sagemaker"), boto3.client("s3")),
        boto3.client("sns"),
        os.environ["REVIEW_TOPIC_ARN"],
    )
