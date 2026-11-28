import io
import json

import pytest

from common.constants import MODEL_PACKAGE_GROUP_NAME, REVIEWER_PROFILE_NAME, STUDIO_DOMAIN_NAME
from notifications import review_notifier
from notifications.review_notifier import ReviewNotifier, handle_event

EXEC_ARN = "arn:aws:sagemaker:us-east-1:123456789012:pipeline/p/execution/abc123"
PACKAGE_ARNS = {
    version: f"arn:aws:sagemaker:us-east-1:123456789012:model-package/{MODEL_PACKAGE_GROUP_NAME}/{version}"
    for version in (1, 2, 3)
}


def report(accuracy, dysk, koilo, false_negatives):
    return {
        "classification_metrics": {"accuracy": {"value": accuracy}},
        "clinical_safety_gates": {
            "dyskeratotic_recall": dysk,
            "koilocytotic_recall": koilo,
            "abnormal_to_normal_false_negatives": false_negatives,
        },
    }


REPORTS = {1: report(0.8716, 0.8537, 0.8049, 9), 2: report(0.9037, 0.939, 0.7317, 10)}


class FakeSageMaker:
    def __init__(self, steps, approved_versions=(1,), failure_reason=None):
        self._steps = steps
        self.approved_versions = approved_versions
        self.failure_reason = failure_reason

    def list_pipeline_execution_steps(self, PipelineExecutionArn, NextToken=None):
        if NextToken is None:
            return {"PipelineExecutionSteps": self._steps[:1], "NextToken": "page-2"}
        return {"PipelineExecutionSteps": self._steps[1:]}

    def list_pipeline_parameters_for_execution(self, PipelineExecutionArn):
        return {
            "PipelineParameters": [
                {"Name": "MinAccuracyThreshold", "Value": "0.85"},
                {"Name": "MinDyskeratoticRecallThreshold", "Value": "0.85"},
                {"Name": "MinKoilocytoticRecallThreshold", "Value": "0.6"},
                {"Name": "Epochs", "Value": "10"},
            ]
        }

    def describe_pipeline_execution(self, PipelineExecutionArn):
        return {"FailureReason": self.failure_reason} if self.failure_reason else {}

    def describe_model_package(self, ModelPackageName):
        version = int(ModelPackageName.rsplit("/", 1)[-1])
        return {
            "ModelPackageArn": ModelPackageName,
            "ModelPackageVersion": version,
            "ModelApprovalStatus": "Approved" if version in self.approved_versions else "PendingManualApproval",
            "ModelMetrics": {"ModelQuality": {"Statistics": {"S3Uri": f"s3://bucket/evaluation/v{version}/evaluation.json"}}},
        }

    def list_model_packages(self, **kwargs):
        assert kwargs["ModelApprovalStatus"] == "Approved"
        versions = sorted(self.approved_versions, reverse=True)
        return {"ModelPackageSummaryList": [{"ModelPackageArn": PACKAGE_ARNS[version]} for version in versions]}


class FakeS3:
    def get_object(self, Bucket, Key):
        version = int(Key.split("/")[1].lstrip("v"))
        return {"Body": io.BytesIO(json.dumps(REPORTS[version]).encode())}


class FakeSns:
    def __init__(self):
        self.published = []

    def publish(self, **kwargs):
        self.published.append(kwargs)


def event(status):
    return {"detail": {"pipelineExecutionArn": EXEC_ARN, "currentPipelineExecutionStatus": status}}


def succeeded_steps(version=2):
    return [
        {"StepName": "RegisterCervicalXceptionModel-RegisterModel", "StepStatus": "Succeeded",
         "Metadata": {"RegisterModel": {"Arn": PACKAGE_ARNS[version]}}},
        {"StepName": "CervicalXceptionTrainStep", "StepStatus": "Succeeded", "Metadata": {"TrainingJob": {}}},
    ]


def run(sagemaker, status):
    sns = FakeSns()
    result = handle_event(event(status), ReviewNotifier(sagemaker, FakeS3()), sns, "arn:topic")
    return result, sns.published


def test_new_version_notifies_metrics_thresholds_and_comparison():
    result, published = run(FakeSageMaker(succeeded_steps()), "Succeeded")
    assert result["action"] == "notified"
    message = published[0]["Message"]
    assert "Modelo v2 pendiente de aprobación" in published[0]["Subject"]
    assert "Versión: 2 (PendingManualApproval)" in message
    assert "Recall Koilocytotic     0.7317  (umbral ≥ 0.60)" in message
    assert "v1: 0.8049 (-0.0732)" in message
    assert "v1: 9 (+1)" in message
    assert "Ejecución del pipeline: abc123" in message
    assert STUDIO_DOMAIN_NAME in message and REVIEWER_PROFILE_NAME in message


def test_first_version_without_approved_reference():
    result, published = run(FakeSageMaker(succeeded_steps(version=1), approved_versions=()), "Succeeded")
    assert result["action"] == "notified"
    assert "No hay una versión aprobada previa" in published[0]["Message"]
    assert "v1:" not in published[0]["Message"]


def test_reference_excludes_the_new_version_itself():
    _, published = run(FakeSageMaker(succeeded_steps(version=2), approved_versions=(2, 1)), "Succeeded")
    assert "última versión aprobada (v1)" in published[0]["Message"]


def test_clinical_gate_failure_is_reported_as_rejection():
    steps = [
        {"StepName": "ClinicalSafetyGateFailed", "StepStatus": "Failed",
         "FailureReason": "Umbrales clínicos no alcanzados. accuracy= 0.81"},
        {"StepName": "CervicalXceptionTrainStep", "StepStatus": "Succeeded", "Metadata": {}},
    ]
    result, published = run(FakeSageMaker(steps), "Failed")
    assert result["action"] == "notified"
    assert "Modelo rechazado por compuertas clínicas" in published[0]["Subject"]
    assert "accuracy= 0.81" in published[0]["Message"]
    assert "no superó las compuertas clínicas" in published[0]["Message"]


def test_technical_failure_includes_reasons():
    steps = [
        {"StepName": "RegisterCervicalXceptionModel-RegisterModel", "StepStatus": "Failed",
         "FailureReason": "AccessDenied CreateModelPackageGroup"},
        {"StepName": "CervicalXceptionTrainStep", "StepStatus": "Succeeded", "Metadata": {}},
    ]
    _, published = run(FakeSageMaker(steps, failure_reason="Step failure"), "Failed")
    assert "Pipeline fallido" in published[0]["Subject"]
    assert "AccessDenied CreateModelPackageGroup" in published[0]["Message"]
    assert "Motivo de la ejecución: Step failure" in published[0]["Message"]
    assert len(published[0]["Subject"]) <= review_notifier.SUBJECT_LIMIT


@pytest.mark.parametrize("status", ["Executing", "Stopped", "Stopping", None])
def test_other_statuses_are_ignored(status):
    result, published = run(FakeSageMaker(succeeded_steps()), status)
    assert result["action"] == "skipped"
    assert published == []


def test_success_without_registration_is_skipped():
    steps = [{"StepName": "CervicalXceptionTrainStep", "StepStatus": "Succeeded", "Metadata": {}},
             {"StepName": "CervicalClinicalEvalStep", "StepStatus": "Succeeded", "Metadata": {}}]
    result, published = run(FakeSageMaker(steps), "Succeeded")
    assert result["action"] == "skipped"
    assert published == []
