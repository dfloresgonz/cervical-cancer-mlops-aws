from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime, timezone

import boto3

from common.constants import ENDPOINT_DEFAULT_INSTANCE_TYPE, MODEL_PACKAGE_GROUP_NAME
from deployment.endpoint_deployer import deploy_model_package

APPROVED = "Approved"


def _log(result: dict) -> dict:
    print(json.dumps(result), flush=True)
    return result


def handle_event(event: dict, sagemaker_client, deployments_table, role_arn: str, instance_type: str) -> dict:
    detail = event.get("detail", {})
    if detail.get("ModelPackageGroupName") != MODEL_PACKAGE_GROUP_NAME or not detail.get("ModelPackageArn"):
        return _log({"action": "skipped", "reason": "evento ajeno al grupo del proyecto"})
    package = sagemaker_client.describe_model_package(ModelPackageName=detail["ModelPackageArn"])
    package_arn = package["ModelPackageArn"]
    status = package["ModelApprovalStatus"]
    key = {"model_package_arn": package_arn}
    already_deployed = "Item" in deployments_table.get_item(Key=key, ConsistentRead=True)
    if status != APPROVED:
        if already_deployed:
            deployments_table.delete_item(Key=key)
        return _log({"action": "skipped", "reason": f"estado actual {status}", "approval_marker_cleared": already_deployed})
    if already_deployed:
        return _log(
            {
                "action": "skipped",
                "reason": "la aprobación de esta versión ya se desplegó; el evento es un cambio de metadatos (p. ej. Model Card)",
                "model_package_version": int(package["ModelPackageVersion"]),
            }
        )
    deployment = deploy_model_package(
        sagemaker_client,
        package_arn,
        int(package["ModelPackageVersion"]),
        role_arn,
        instance_type,
    )
    approved_by = package.get("LastModifiedBy", {}).get("UserProfileName")
    deployments_table.put_item(
        Item={
            **key,
            "model_package_version": int(package["ModelPackageVersion"]),
            "deployed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "deployment_action": deployment.action,
            "approved_by": approved_by or "desconocido",
        }
    )
    return _log({**asdict(deployment), "approved_by": approved_by})


def handler(event, context):
    return handle_event(
        event,
        boto3.client("sagemaker"),
        boto3.resource("dynamodb").Table(os.environ["DEPLOYMENTS_TABLE_NAME"]),
        os.environ["SAGEMAKER_EXECUTION_ROLE_ARN"],
        os.environ.get("ENDPOINT_INSTANCE_TYPE", ENDPOINT_DEFAULT_INSTANCE_TYPE),
    )
