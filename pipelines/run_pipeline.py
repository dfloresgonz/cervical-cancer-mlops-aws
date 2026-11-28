from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import boto3
from sagemaker.workflow.pipeline_context import PipelineSession

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common.constants import STACK_NAME, TRAINING_DEFAULT_INSTANCE_TYPE, sagemaker_tags
from pipeline import PipelineConfig, build_pipeline

TERMINAL_STATUSES = {"Succeeded", "Failed", "Stopped"}


def stack_outputs(cloudformation_client, stack_name: str = STACK_NAME) -> dict[str, str]:
    stack = cloudformation_client.describe_stacks(StackName=stack_name)["Stacks"][0]
    return {item["OutputKey"]: item["OutputValue"] for item in stack.get("Outputs", [])}


def print_step_statuses(sagemaker_client, execution_arn: str) -> dict[str, str]:
    steps = sagemaker_client.list_pipeline_execution_steps(PipelineExecutionArn=execution_arn, SortOrder="Ascending")
    statuses = {step["StepName"]: step["StepStatus"] for step in steps["PipelineExecutionSteps"]}
    for step in steps["PipelineExecutionSteps"]:
        reason = f" | {step['FailureReason']}" if step.get("FailureReason") else ""
        print(f"    {step['StepName']:<34} {step['StepStatus']}{reason}", flush=True)
    return statuses


def wait_for_execution(sagemaker_client, execution_arn: str, poll_seconds: int) -> str:
    last_snapshot = None
    while True:
        execution = sagemaker_client.describe_pipeline_execution(PipelineExecutionArn=execution_arn)
        status = execution["PipelineExecutionStatus"]
        steps = sagemaker_client.list_pipeline_execution_steps(PipelineExecutionArn=execution_arn)
        snapshot = (status, tuple(sorted((s["StepName"], s["StepStatus"]) for s in steps["PipelineExecutionSteps"])))
        if snapshot != last_snapshot:
            print(f"[{time.strftime('%H:%M:%S')}] Pipeline: {status}", flush=True)
            print_step_statuses(sagemaker_client, execution_arn)
            last_snapshot = snapshot
        if status in TERMINAL_STATUSES:
            if execution.get("FailureReason"):
                print(f"FailureReason: {execution['FailureReason']}", flush=True)
            return status
        time.sleep(poll_seconds)


def print_evaluation_report(s3_client, bucket: str, execution_arn: str) -> None:
    execution_id = execution_arn.rsplit("/", 1)[-1]
    key = f"evaluation/{execution_id}/evaluation.json"
    try:
        report = json.loads(s3_client.get_object(Bucket=bucket, Key=key)["Body"].read())
    except s3_client.exceptions.NoSuchKey:
        return
    print(f"evaluation.json (s3://{bucket}/{key}):", flush=True)
    print(json.dumps(report["classification_metrics"]["accuracy"]), flush=True)
    print(json.dumps(report["clinical_safety_gates"]), flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--training-instance-type", default=TRAINING_DEFAULT_INSTANCE_TYPE)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--min-koilocytotic-recall", type=float, default=None)
    parser.add_argument("--poll-seconds", type=int, default=30)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    boto_session = boto3.session.Session()
    outputs = stack_outputs(boto_session.client("cloudformation"))
    bucket = outputs["BucketName"]
    role_arn = outputs["SageMakerExecutionRoleArn"]
    session = PipelineSession(boto_session=boto_session, default_bucket=bucket)
    pipeline = build_pipeline(
        PipelineConfig(
            region=boto_session.region_name,
            role_arn=role_arn,
            bucket=bucket,
            training_instance_type=args.training_instance_type,
        ),
        session,
    )
    response = pipeline.upsert(role_arn=role_arn, tags=sagemaker_tags())
    print(f"Pipeline actualizado: {response['PipelineArn']}", flush=True)
    if not args.execute:
        return
    parameters = {}
    if args.epochs is not None:
        parameters["Epochs"] = args.epochs
    if args.min_koilocytotic_recall is not None:
        parameters["MinKoilocytoticRecallThreshold"] = args.min_koilocytotic_recall
    execution = pipeline.start(parameters=parameters or None)
    print(f"Ejecución iniciada: {execution.arn}", flush=True)
    if not args.wait:
        return
    sagemaker_client = boto_session.client("sagemaker")
    status = wait_for_execution(sagemaker_client, execution.arn, args.poll_seconds)
    print_evaluation_report(boto_session.client("s3"), bucket, execution.arn)
    print(f"Estado final: {status}", flush=True)
    if status != "Succeeded":
        sys.exit(1)


if __name__ == "__main__":
    main()
