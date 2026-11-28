from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from sagemaker import image_uris
from sagemaker.inputs import TrainingInput
from sagemaker.model import Model
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import FrameworkProcessor, ProcessingInput, ProcessingOutput
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.tensorflow import TensorFlow, TensorFlowProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.execution_variables import ExecutionVariables
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterFloat, ParameterInteger, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep, TrainingStep

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO_ROOT / "src"
BUILD_ROOT = Path(__file__).resolve().parent / "build"
sys.path.insert(0, str(SOURCE_ROOT))

from common.constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    ENDPOINT_ALTERNATIVE_INSTANCE_TYPE,
    ENDPOINT_DEFAULT_INSTANCE_TYPE,
    EVALUATION_PREFIX,
    EVALUATION_REPORT_NAME,
    MIN_ACCURACY,
    MIN_DYSKERATOTIC_RECALL,
    MIN_KOILOCYTOTIC_RECALL,
    MODEL_PACKAGE_GROUP_NAME,
    PIPELINE_NAME,
    PROCESSED_PREFIX,
    PROCESSING_INSTANCE_TYPE,
    RAW_PREFIX,
    SKLEARN_FRAMEWORK_VERSION,
    TENSORFLOW_FRAMEWORK_VERSION,
    TENSORFLOW_PY_VERSION,
    TRAINING_DEFAULT_INSTANCE_TYPE,
    sagemaker_tags,
)

PROCESSING_ROOT = "/opt/ml/processing"
SPLIT_CHANNELS = ("train", "validation", "test")
CONTENT_TYPES = ["application/x-image", "image/bmp", "image/png", "image/jpeg"]
METRIC_DEFINITIONS = [
    {"Name": name, "Regex": rf"{name}=([0-9\.]+)"}
    for name in ("train_loss", "train_accuracy", "val_loss", "val_accuracy")
]


@dataclass(frozen=True)
class PipelineConfig:
    region: str
    role_arn: str
    bucket: str
    training_instance_type: str = TRAINING_DEFAULT_INSTANCE_TYPE


def stage_source(component: str, packages: tuple[str, ...]) -> Path:
    target = BUILD_ROOT / component
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    for package in ("common", *packages):
        shutil.copytree(SOURCE_ROOT / package, target / package, ignore=ignore)
    shutil.copy2(SOURCE_ROOT / component / "requirements.txt", target / "requirements.txt")
    return target


def execution_uri(bucket: str, prefix: str, *suffix: str) -> Join:
    return Join(on="/", values=[f"s3://{bucket}", prefix.rstrip("/"), ExecutionVariables.PIPELINE_EXECUTION_ID, *suffix])


def build_pipeline(config: PipelineConfig, session: PipelineSession) -> Pipeline:
    tags = sagemaker_tags()
    input_raw_data_uri = ParameterString("InputRawDataUri", default_value=f"s3://{config.bucket}/{RAW_PREFIX}")
    epochs = ParameterInteger("Epochs", default_value=DEFAULT_EPOCHS)
    batch_size = ParameterInteger("BatchSize", default_value=DEFAULT_BATCH_SIZE)
    learning_rate = ParameterFloat("LearningRate", default_value=DEFAULT_LEARNING_RATE)
    min_accuracy = ParameterFloat("MinAccuracyThreshold", default_value=MIN_ACCURACY)
    min_dyskeratotic_recall = ParameterFloat("MinDyskeratoticRecallThreshold", default_value=MIN_DYSKERATOTIC_RECALL)
    min_koilocytotic_recall = ParameterFloat("MinKoilocytoticRecallThreshold", default_value=MIN_KOILOCYTOTIC_RECALL)
    approval_status = ParameterString("ModelApprovalStatus", default_value="PendingManualApproval")
    code_location = f"s3://{config.bucket}/pipelines/code"

    preprocess_processor = FrameworkProcessor(
        estimator_cls=SKLearn,
        framework_version=SKLEARN_FRAMEWORK_VERSION,
        role=config.role_arn,
        instance_count=1,
        instance_type=PROCESSING_INSTANCE_TYPE,
        base_job_name="ceca-preprocess",
        code_location=code_location,
        sagemaker_session=session,
        tags=tags,
    )
    step_preprocess = ProcessingStep(
        name="CervicalDataPreprocessStep",
        step_args=preprocess_processor.run(
            code="processing/preprocess.py",
            source_dir=str(stage_source("processing", ("processing",))),
            inputs=[ProcessingInput(source=input_raw_data_uri, destination=f"{PROCESSING_ROOT}/input/raw")],
            outputs=[
                ProcessingOutput(
                    output_name=channel,
                    source=f"{PROCESSING_ROOT}/output/{channel}",
                    destination=execution_uri(config.bucket, PROCESSED_PREFIX, channel),
                )
                for channel in SPLIT_CHANNELS
            ]
            + [
                ProcessingOutput(
                    output_name="summary",
                    source=f"{PROCESSING_ROOT}/output/summary",
                    destination=execution_uri(config.bucket, PROCESSED_PREFIX, "summary"),
                )
            ],
        ),
    )
    processed_outputs = step_preprocess.properties.ProcessingOutputConfig.Outputs

    estimator = TensorFlow(
        entry_point="training/train.py",
        source_dir=str(stage_source("training", ("training", "inference"))),
        framework_version=TENSORFLOW_FRAMEWORK_VERSION,
        py_version=TENSORFLOW_PY_VERSION,
        role=config.role_arn,
        instance_count=1,
        instance_type=config.training_instance_type,
        model_dir=False,
        disable_profiler=True,
        hyperparameters={"epochs": epochs, "batch-size": batch_size, "learning-rate": learning_rate},
        metric_definitions=METRIC_DEFINITIONS,
        output_path=f"s3://{config.bucket}/models",
        code_location=code_location,
        base_job_name="ceca-train",
        sagemaker_session=session,
        tags=tags,
    )
    step_train = TrainingStep(
        name="CervicalXceptionTrainStep",
        step_args=estimator.fit(
            inputs={
                "train": TrainingInput(s3_data=processed_outputs["train"].S3Output.S3Uri),
                "validation": TrainingInput(s3_data=processed_outputs["validation"].S3Output.S3Uri),
            }
        ),
    )
    model_artifacts = step_train.properties.ModelArtifacts.S3ModelArtifacts

    evaluation_report = PropertyFile(name="EvaluationReport", output_name="evaluation", path=EVALUATION_REPORT_NAME)
    evaluation_processor = TensorFlowProcessor(
        framework_version=TENSORFLOW_FRAMEWORK_VERSION,
        py_version=TENSORFLOW_PY_VERSION,
        role=config.role_arn,
        instance_count=1,
        instance_type=PROCESSING_INSTANCE_TYPE,
        base_job_name="ceca-evaluate",
        code_location=code_location,
        sagemaker_session=session,
        tags=tags,
    )
    evaluation_destination = execution_uri(config.bucket, EVALUATION_PREFIX)
    step_evaluate = ProcessingStep(
        name="CervicalClinicalEvalStep",
        step_args=evaluation_processor.run(
            code="training/evaluate.py",
            source_dir=str(stage_source("training", ("training", "inference"))),
            inputs=[
                ProcessingInput(source=model_artifacts, destination=f"{PROCESSING_ROOT}/model"),
                ProcessingInput(
                    source=processed_outputs["test"].S3Output.S3Uri, destination=f"{PROCESSING_ROOT}/test"
                ),
            ],
            outputs=[
                ProcessingOutput(
                    output_name="evaluation",
                    source=f"{PROCESSING_ROOT}/evaluation",
                    destination=evaluation_destination,
                )
            ],
        ),
        property_files=[evaluation_report],
    )

    inference_image = image_uris.retrieve(
        framework="tensorflow",
        region=config.region,
        version=TENSORFLOW_FRAMEWORK_VERSION,
        instance_type=ENDPOINT_DEFAULT_INSTANCE_TYPE,
        image_scope="inference",
    )
    model = Model(
        image_uri=inference_image,
        model_data=model_artifacts,
        role=config.role_arn,
        sagemaker_session=session,
    )
    step_register = ModelStep(
        name="RegisterCervicalXceptionModel",
        step_args=model.register(
            content_types=CONTENT_TYPES,
            response_types=["application/json"],
            inference_instances=[ENDPOINT_DEFAULT_INSTANCE_TYPE, ENDPOINT_ALTERNATIVE_INSTANCE_TYPE],
            transform_instances=[ENDPOINT_DEFAULT_INSTANCE_TYPE],
            model_package_group_name=MODEL_PACKAGE_GROUP_NAME,
            approval_status=approval_status,
            model_metrics=ModelMetrics(
                model_statistics=MetricsSource(
                    s3_uri=Join(on="/", values=[evaluation_destination, EVALUATION_REPORT_NAME]),
                    content_type="application/json",
                )
            ),
            description="Xception SIPaKMeD registrado por ceca-prod-xception-pipeline",
        ),
    )

    def metric(json_path: str) -> JsonGet:
        return JsonGet(step_name=step_evaluate.name, property_file=evaluation_report, json_path=json_path)

    step_fail = FailStep(
        name="ClinicalSafetyGateFailed",
        error_message=Join(
            on=" ",
            values=[
                "Umbrales clínicos no alcanzados. accuracy=",
                metric("classification_metrics.accuracy.value"),
                "dyskeratotic_recall=",
                metric("classification_metrics.per_class.Dyskeratotic.recall"),
                "koilocytotic_recall=",
                metric("classification_metrics.per_class.Koilocytotic.recall"),
            ],
        ),
    )
    step_condition = ConditionStep(
        name="ClinicalRecallSafetyCondition",
        conditions=[
            ConditionGreaterThanOrEqualTo(left=metric("classification_metrics.accuracy.value"), right=min_accuracy),
            ConditionGreaterThanOrEqualTo(
                left=metric("classification_metrics.per_class.Dyskeratotic.recall"), right=min_dyskeratotic_recall
            ),
            ConditionGreaterThanOrEqualTo(
                left=metric("classification_metrics.per_class.Koilocytotic.recall"), right=min_koilocytotic_recall
            ),
        ],
        if_steps=[step_register],
        else_steps=[step_fail],
    )

    return Pipeline(
        name=PIPELINE_NAME,
        parameters=[
            input_raw_data_uri,
            epochs,
            batch_size,
            learning_rate,
            min_accuracy,
            min_dyskeratotic_recall,
            min_koilocytotic_recall,
            approval_status,
        ],
        steps=[step_preprocess, step_train, step_evaluate, step_condition],
        sagemaker_session=session,
        pipeline_experiment_config=None,
    )
