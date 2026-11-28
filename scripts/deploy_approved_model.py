from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common.constants import (
    ENDPOINT_ALTERNATIVE_INSTANCE_TYPE,
    ENDPOINT_DEFAULT_INSTANCE_TYPE,
    ENDPOINT_NAME,
    LAB_INBOX_PREFIX,
    MODEL_PACKAGE_GROUP_NAME,
    RAW_PREFIX,
    STACK_NAME,
)
from deployment.endpoint_deployer import deploy_model_package

LAB_INBOX_INDEX_KEY = f"{LAB_INBOX_PREFIX}lab_inbox.json"
WARM_INVOCATIONS = 5


def stack_outputs(cloudformation_client) -> dict[str, str]:
    stack = cloudformation_client.describe_stacks(StackName=STACK_NAME)["Stacks"][0]
    return {item["OutputKey"]: item["OutputValue"] for item in stack.get("Outputs", [])}


def latest_approved_package(sagemaker_client, model_package_arn: str | None) -> dict:
    if model_package_arn:
        package = sagemaker_client.describe_model_package(ModelPackageName=model_package_arn)
    else:
        summaries = sagemaker_client.list_model_packages(
            ModelPackageGroupName=MODEL_PACKAGE_GROUP_NAME,
            ModelApprovalStatus="Approved",
            SortBy="CreationTime",
            SortOrder="Descending",
            MaxResults=1,
        )["ModelPackageSummaryList"]
        if not summaries:
            raise RuntimeError(
                f"No hay versiones Approved en {MODEL_PACKAGE_GROUP_NAME}. "
                "Apruébala en SageMaker Studio > Models > Registered models."
            )
        package = sagemaker_client.describe_model_package(ModelPackageName=summaries[0]["ModelPackageArn"])
    if package["ModelApprovalStatus"] != "Approved":
        raise RuntimeError(f"La versión {package['ModelPackageVersion']} está en {package['ModelApprovalStatus']}")
    return package


def wait_until_in_service(sagemaker_client) -> None:
    started = time.perf_counter()
    sagemaker_client.get_waiter("endpoint_in_service").wait(
        EndpointName=ENDPOINT_NAME, WaiterConfig={"Delay": 30, "MaxAttempts": 80}
    )
    endpoint = sagemaker_client.describe_endpoint(EndpointName=ENDPOINT_NAME)
    print(
        f"{ENDPOINT_NAME} InService con {endpoint['EndpointConfigName']} "
        f"(espera {time.perf_counter() - started:.0f} s)",
        flush=True,
    )


def smoke_test_samples(s3_client, bucket: str) -> list[tuple[str, str, bytes]]:
    try:
        index = json.loads(s3_client.get_object(Bucket=bucket, Key=LAB_INBOX_INDEX_KEY)["Body"].read())
        samples = [(entry["s3_key"], entry["ground_truth"]) for entry in index["samples"][:5]]
    except s3_client.exceptions.NoSuchKey:
        samples = []
        for label in ("Dyskeratotic", "Koilocytotic", "Metaplastic", "Parabasal", "Superficial-Intermediate"):
            listing = s3_client.list_objects_v2(Bucket=bucket, Prefix=f"{RAW_PREFIX}im_{label}/", MaxKeys=1)
            samples.append((listing["Contents"][0]["Key"], label))
    return [(key, truth, s3_client.get_object(Bucket=bucket, Key=key)["Body"].read()) for key, truth in samples]


def smoke_test(runtime_client, s3_client, bucket: str) -> None:
    samples = smoke_test_samples(s3_client, bucket)
    for key, truth, image_bytes in samples:
        started = time.perf_counter()
        response = runtime_client.invoke_endpoint(EndpointName=ENDPOINT_NAME, ContentType="image/bmp", Body=image_bytes)
        elapsed_ms = (time.perf_counter() - started) * 1000
        prediction = json.loads(response["Body"].read())
        print(
            f"  {key.rsplit('/', 1)[-1]:<14} real={truth:<25} pred={prediction['predicted_class']:<25} "
            f"conf={prediction['confidence']:.4f} priority={prediction['requires_priority_review']} ({elapsed_ms:.0f} ms)",
            flush=True,
        )
    _, _, image_bytes = samples[0]
    latencies = []
    for _ in range(WARM_INVOCATIONS):
        started = time.perf_counter()
        runtime_client.invoke_endpoint(EndpointName=ENDPOINT_NAME, ContentType="image/bmp", Body=image_bytes)["Body"].read()
        latencies.append((time.perf_counter() - started) * 1000)
    print(
        f"Latencia cliente->endpoint en caliente: mediana {statistics.median(latencies):.0f} ms, "
        f"máx {max(latencies):.0f} ms ({WARM_INVOCATIONS} invocaciones)",
        flush=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-package-arn", default=None)
    parser.add_argument(
        "--instance-type",
        default=ENDPOINT_DEFAULT_INSTANCE_TYPE,
        choices=[ENDPOINT_DEFAULT_INSTANCE_TYPE, ENDPOINT_ALTERNATIVE_INSTANCE_TYPE],
    )
    parser.add_argument("--smoke-test-only", action="store_true")
    parser.add_argument("--skip-smoke-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    session = boto3.session.Session()
    outputs = stack_outputs(session.client("cloudformation"))
    sagemaker_client = session.client("sagemaker")
    if not args.smoke_test_only:
        package = latest_approved_package(sagemaker_client, args.model_package_arn)
        result = deploy_model_package(
            sagemaker_client,
            package["ModelPackageArn"],
            int(package["ModelPackageVersion"]),
            outputs["SageMakerExecutionRoleArn"],
            args.instance_type,
        )
        print(f"Despliegue manual de la versión {result.model_package_version}: {result.action}", flush=True)
    wait_until_in_service(sagemaker_client)
    if not args.skip_smoke_test:
        smoke_test(session.client("sagemaker-runtime"), session.client("s3"), outputs["BucketName"])


if __name__ == "__main__":
    main()
