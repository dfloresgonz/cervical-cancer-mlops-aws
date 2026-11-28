from __future__ import annotations

from dataclasses import dataclass

from common.constants import (
    ENDPOINT_5XX_ALARM_NAME,
    ENDPOINT_CONFIG_NAME,
    ENDPOINT_DEFAULT_INSTANCE_TYPE,
    ENDPOINT_LATENCY_ALARM_NAME,
    ENDPOINT_NAME,
    MODEL_NAME,
    sagemaker_tags,
)

VARIANT_NAME = "AllTraffic"
BAKE_SECONDS = 300
TERMINATION_WAIT_SECONDS = 120


@dataclass(frozen=True)
class DeploymentResult:
    action: str
    endpoint_name: str
    endpoint_config_name: str
    model_name: str
    model_package_version: int


def versioned_names(model_package_version: int) -> tuple[str, str]:
    return f"{MODEL_NAME}-v{model_package_version}", f"{ENDPOINT_CONFIG_NAME}-v{model_package_version}"


def blue_green_deployment_config() -> dict:
    return {
        "BlueGreenUpdatePolicy": {
            "TrafficRoutingConfiguration": {"Type": "ALL_AT_ONCE", "WaitIntervalInSeconds": BAKE_SECONDS},
            "TerminationWaitInSeconds": TERMINATION_WAIT_SECONDS,
            "MaximumExecutionTimeoutInSeconds": 3600,
        },
        "AutoRollbackConfiguration": {
            "Alarms": [{"AlarmName": ENDPOINT_5XX_ALARM_NAME}, {"AlarmName": ENDPOINT_LATENCY_ALARM_NAME}]
        },
    }


def _is_not_found(error: Exception) -> bool:
    message = str(error)
    return "Could not find" in message or "does not exist" in message


def _model_exists(sagemaker_client, model_name: str) -> bool:
    try:
        sagemaker_client.describe_model(ModelName=model_name)
        return True
    except sagemaker_client.exceptions.ClientError as error:
        if _is_not_found(error):
            return False
        raise


def _endpoint_config_exists(sagemaker_client, config_name: str) -> bool:
    try:
        sagemaker_client.describe_endpoint_config(EndpointConfigName=config_name)
        return True
    except sagemaker_client.exceptions.ClientError as error:
        if _is_not_found(error):
            return False
        raise


def current_endpoint(sagemaker_client) -> dict | None:
    try:
        return sagemaker_client.describe_endpoint(EndpointName=ENDPOINT_NAME)
    except sagemaker_client.exceptions.ClientError as error:
        if _is_not_found(error):
            return None
        raise


def ensure_model_and_config(
    sagemaker_client, model_package_arn: str, model_package_version: int, role_arn: str, instance_type: str
) -> tuple[str, str]:
    model_name, config_name = versioned_names(model_package_version)
    tags = sagemaker_tags()
    if not _model_exists(sagemaker_client, model_name):
        sagemaker_client.create_model(
            ModelName=model_name,
            PrimaryContainer={"ModelPackageName": model_package_arn},
            ExecutionRoleArn=role_arn,
            Tags=tags,
        )
    if not _endpoint_config_exists(sagemaker_client, config_name):
        sagemaker_client.create_endpoint_config(
            EndpointConfigName=config_name,
            ProductionVariants=[
                {
                    "VariantName": VARIANT_NAME,
                    "ModelName": model_name,
                    "InitialInstanceCount": 1,
                    "InstanceType": instance_type,
                }
            ],
            Tags=tags,
        )
    return model_name, config_name


def deploy_model_package(
    sagemaker_client,
    model_package_arn: str,
    model_package_version: int,
    role_arn: str,
    instance_type: str = ENDPOINT_DEFAULT_INSTANCE_TYPE,
) -> DeploymentResult:
    model_name, config_name = ensure_model_and_config(
        sagemaker_client, model_package_arn, model_package_version, role_arn, instance_type
    )
    endpoint = current_endpoint(sagemaker_client)
    if endpoint is None:
        sagemaker_client.create_endpoint(EndpointName=ENDPOINT_NAME, EndpointConfigName=config_name, Tags=sagemaker_tags())
        action = "created"
    elif endpoint["EndpointConfigName"] == config_name:
        action = "already_deployed"
    elif endpoint["EndpointStatus"] != "InService":
        raise RuntimeError(f"{ENDPOINT_NAME} está en {endpoint['EndpointStatus']}; no se puede actualizar ahora")
    else:
        sagemaker_client.update_endpoint(
            EndpointName=ENDPOINT_NAME,
            EndpointConfigName=config_name,
            DeploymentConfig=blue_green_deployment_config(),
        )
        action = "blue_green_update"
    return DeploymentResult(action, ENDPOINT_NAME, config_name, model_name, model_package_version)
