from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import boto3
from botocore.exceptions import ClientError

from common.constants import COUNTER_ID, PIPELINE_NAME, RETRAIN_SAMPLE_THRESHOLD

ACTIVE_STATUSES = ("Executing", "Stopping")
CLIENT_TOKEN_MIN_LENGTH = 32


def latest_counter_image(records: list[dict]) -> tuple[str, int, int] | None:
    selected = None
    for record in records:
        image = record.get("dynamodb", {}).get("NewImage", {})
        if image.get("counter_id", {}).get("S") != COUNTER_ID:
            continue
        count = int(image.get("validated_images_count", {}).get("N", "0"))
        threshold = int(image.get("retrain_threshold", {}).get("N", str(RETRAIN_SAMPLE_THRESHOLD)))
        selected = (record["eventID"], count, threshold)
    return selected


def active_execution(sagemaker_client, pipeline_name: str) -> str | None:
    summaries = sagemaker_client.list_pipeline_executions(
        PipelineName=pipeline_name, SortBy="CreationTime", SortOrder="Descending", MaxResults=10
    )["PipelineExecutionSummaries"]
    for summary in summaries:
        if summary["PipelineExecutionStatus"] in ACTIVE_STATUSES:
            return summary["PipelineExecutionArn"]
    return None


def client_request_token(event_id: str) -> str:
    return f"feedback-{event_id}".ljust(CLIENT_TOKEN_MIN_LENGTH, "0")[:128]


def handle_records(records: list[dict], sagemaker_client, table, pipeline_name: str = PIPELINE_NAME) -> dict:
    counter = latest_counter_image(records)
    if counter is None:
        return {"action": "skipped", "reason": "sin registros del contador"}
    event_id, count, threshold = counter
    if count < threshold:
        return {"action": "skipped", "reason": f"contador {count} < umbral {threshold}"}
    running = active_execution(sagemaker_client, pipeline_name)
    if running:
        return {"action": "skipped", "reason": "pipeline en ejecución", "pipeline_execution_arn": running}
    now = datetime.now(timezone.utc)
    execution_arn = sagemaker_client.start_pipeline_execution(
        PipelineName=pipeline_name,
        PipelineExecutionDisplayName=f"feedback-{now.strftime('%Y%m%d-%H%M%S')}",
        PipelineExecutionDescription=f"Reentrenamiento por {count} imágenes validadas por patólogos",
        ClientRequestToken=client_request_token(event_id),
    )["PipelineExecutionArn"]
    try:
        table.update_item(
            Key={"counter_id": COUNTER_ID},
            UpdateExpression=(
                "ADD validated_images_count :negative_threshold "
                "SET last_pipeline_execution_arn = :arn, last_retrain_at = :now, updated_at = :now"
            ),
            ConditionExpression="validated_images_count >= :threshold",
            ExpressionAttributeValues={
                ":negative_threshold": -threshold,
                ":threshold": threshold,
                ":arn": execution_arn,
                ":now": now.isoformat(),
            },
        )
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") != "ConditionalCheckFailedException":
            raise
    return {"action": "started", "pipeline_execution_arn": execution_arn, "validated_images_count": count}


def handler(event, context):
    result = handle_records(
        event.get("Records", []),
        boto3.client("sagemaker"),
        boto3.resource("dynamodb").Table(os.environ["COUNTER_TABLE_NAME"]),
        os.environ.get("PIPELINE_NAME", PIPELINE_NAME),
    )
    print(json.dumps(result), flush=True)
    return result
