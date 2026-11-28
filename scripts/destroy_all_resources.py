from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from common.constants import (
    DEFAULT_TAGS,
    ENDPOINT_CONFIG_NAME,
    ENDPOINT_NAME,
    ENV_NAME,
    MODEL_NAME,
    MODEL_PACKAGE_GROUP_NAME,
    PIPELINE_NAME,
    PROJECT_PREFIX,
    STACK_NAME,
    REVIEWER_EMAIL_PARAMETER_NAME,
    STUDIO_DOMAIN_NAME,
    bucket_name,
)

OWN_LOG_GROUP_PREFIXES = (
    f"/aws/lambda/{PROJECT_PREFIX}-{ENV_NAME}-",
    f"/aws/sagemaker/Endpoints/{PROJECT_PREFIX}-{ENV_NAME}-",
)
SHARED_JOB_LOG_GROUPS = ("/aws/sagemaker/TrainingJobs", "/aws/sagemaker/ProcessingJobs")
IMMUTABLE_HISTORY_TYPES = ("training-job", "processing-job")
LINEAGE_TYPES = ("experiment-trial-component", "context", "action", "artifact")
ACTIVE_EXECUTION_STATUSES = ("Executing", "Stopping")
POLL_SECONDS = 15
INFRA_DIR = REPO_ROOT / "infra"


def is_own_log_group(name: str) -> bool:
    return name.startswith(OWN_LOG_GROUP_PREFIXES) and name not in SHARED_JOB_LOG_GROUPS


def sagemaker_resource_type(arn: str) -> str:
    return arn.split(":", 5)[5].split("/", 1)[0] if arn.count(":") >= 5 else ""


def classify_remaining(arns: list[str]) -> tuple[list[str], list[str], list[str]]:
    orphans, history, lineage = [], [], []
    for arn in arns:
        service = arn.split(":")[2]
        resource_type = sagemaker_resource_type(arn) if service == "sagemaker" else ""
        if resource_type in IMMUTABLE_HISTORY_TYPES:
            history.append(arn)
        elif resource_type in LINEAGE_TYPES:
            lineage.append(arn)
        else:
            orphans.append(arn)
    return orphans, history, lineage


class Destroyer:
    def __init__(self, session: boto3.session.Session, dry_run: bool) -> None:
        self.session = session
        self.dry_run = dry_run
        self.region = session.region_name
        self.account = session.client("sts").get_caller_identity()["Account"]
        self.bucket = bucket_name(self.account, self.region)
        self.sagemaker = session.client("sagemaker")
        self.s3 = session.client("s3")
        self.logs = session.client("logs")
        self.tagging = session.client("resourcegroupstaggingapi")
        self.ec2 = session.client("ec2")
        self.ssm = session.client("ssm")
        self.project_domain_ids: list[str] = []

    def act(self, description: str, call, *args, **kwargs) -> bool:
        print(f"    {'[dry-run] ' if self.dry_run else ''}{description}", flush=True)
        if self.dry_run:
            return True
        try:
            call(*args, **kwargs)
            return True
        except ClientError as error:
            print(f"      ! {error.response.get('Error', {}).get('Message', error)}", flush=True)
            return False

    @staticmethod
    def step(number: int, title: str) -> None:
        print(f"\n[{number}/6] {title}", flush=True)

    def _paginate(self, client, operation: str, key: str, **kwargs) -> list:
        items = []
        for page in client.get_paginator(operation).paginate(**kwargs):
            items.extend(page.get(key, []))
        return items

    def delete_endpoint_resources(self) -> None:
        self.step(1, "SageMaker Endpoint, EndpointConfigs y Models")
        endpoints = [
            item["EndpointName"]
            for item in self._paginate(self.sagemaker, "list_endpoints", "Endpoints", NameContains=ENDPOINT_NAME)
            if item["EndpointName"] == ENDPOINT_NAME
        ]
        for name in endpoints:
            if self.act(f"Eliminar endpoint {name} (recurso con costo por hora)", self.sagemaker.delete_endpoint, EndpointName=name) and not self.dry_run:
                self.sagemaker.get_waiter("endpoint_deleted").wait(EndpointName=name, WaiterConfig={"Delay": POLL_SECONDS, "MaxAttempts": 80})
        configs = self._paginate(self.sagemaker, "list_endpoint_configs", "EndpointConfigs", NameContains=ENDPOINT_CONFIG_NAME)
        for config in configs:
            if config["EndpointConfigName"].startswith(ENDPOINT_CONFIG_NAME):
                self.act(
                    f"Eliminar endpoint config {config['EndpointConfigName']}",
                    self.sagemaker.delete_endpoint_config,
                    EndpointConfigName=config["EndpointConfigName"],
                )
        for model in self._paginate(self.sagemaker, "list_models", "Models", NameContains=MODEL_NAME):
            if model["ModelName"].startswith(MODEL_NAME):
                self.act(f"Eliminar model {model['ModelName']}", self.sagemaker.delete_model, ModelName=model["ModelName"])
        if not endpoints and not configs:
            print("    (sin endpoint ni configuraciones)", flush=True)

    def delete_pipeline(self) -> None:
        self.step(2, f"SageMaker Pipeline {PIPELINE_NAME}")
        try:
            executions = self._paginate(
                self.sagemaker, "list_pipeline_executions", "PipelineExecutionSummaries", PipelineName=PIPELINE_NAME
            )
        except ClientError as error:
            if "does not exist" in str(error) or "ResourceNotFound" in str(error):
                print("    (el pipeline no existe)", flush=True)
                return
            raise
        active = [item["PipelineExecutionArn"] for item in executions if item["PipelineExecutionStatus"] in ACTIVE_EXECUTION_STATUSES]
        for arn in active:
            self.act(f"Detener ejecución {arn.rsplit('/', 1)[-1]}", self.sagemaker.stop_pipeline_execution, PipelineExecutionArn=arn)
        if active and not self.dry_run:
            self._wait_executions_stopped(active)
        self.act(
            f"Eliminar pipeline {PIPELINE_NAME} ({len(executions)} ejecuciones en el historial)",
            self.sagemaker.delete_pipeline,
            PipelineName=PIPELINE_NAME,
        )

    def _wait_executions_stopped(self, arns: list[str]) -> None:
        pending = set(arns)
        while pending:
            for arn in list(pending):
                status = self.sagemaker.describe_pipeline_execution(PipelineExecutionArn=arn)["PipelineExecutionStatus"]
                if status not in ACTIVE_EXECUTION_STATUSES:
                    pending.discard(arn)
            if pending:
                time.sleep(POLL_SECONDS)

    def delete_model_packages(self) -> None:
        self.step(3, f"Versiones del Model Registry ({MODEL_PACKAGE_GROUP_NAME})")
        try:
            packages = self._paginate(
                self.sagemaker, "list_model_packages", "ModelPackageSummaryList", ModelPackageGroupName=MODEL_PACKAGE_GROUP_NAME
            )
        except ClientError as error:
            print(f"    (sin grupo: {error.response.get('Error', {}).get('Message')})", flush=True)
            return
        if not packages:
            print("    (sin versiones registradas)", flush=True)
        for package in packages:
            self.act(
                f"Eliminar versión {package['ModelPackageVersion']} ({package['ModelApprovalStatus']})",
                self.sagemaker.delete_model_package,
                ModelPackageName=package["ModelPackageArn"],
            )

    def empty_bucket(self) -> None:
        self.step(4, f"Vaciado del bucket {self.bucket}")
        try:
            self.s3.head_bucket(Bucket=self.bucket)
        except ClientError:
            print("    (el bucket no existe)", flush=True)
            return
        keys = [item["Key"] for item in self._paginate(self.s3, "list_objects_v2", "Contents", Bucket=self.bucket)]
        print(f"    {'[dry-run] ' if self.dry_run else ''}Eliminar {len(keys)} objetos", flush=True)
        if self.dry_run:
            return
        for start in range(0, len(keys), 1000):
            batch = [{"Key": key} for key in keys[start : start + 1000]]
            self.s3.delete_objects(Bucket=self.bucket, Delete={"Objects": batch, "Quiet": True})

    def cdk_destroy(self, skip: bool) -> None:
        self.step(5, f"cdk destroy {STACK_NAME}")
        self.prepare_project_studio_domain()
        command = ["npx", "--yes", "aws-cdk@2", "destroy", "--force", STACK_NAME]
        if skip:
            print("    (omitido por --skip-cdk)", flush=True)
            return
        print(f"    {'[dry-run] ' if self.dry_run else ''}{' '.join(command)} (en {INFRA_DIR})", flush=True)
        if self.dry_run:
            return
        if shutil.which("npx") is None:
            raise RuntimeError("npx no está en el PATH: ejecuta `nvm use v24.14.1` y vuelve a correr el script")
        env = {**os.environ, "JSII_SILENCE_WARNING_DEPRECATED_NODE_VERSION": "1"}
        subprocess.run(command, cwd=INFRA_DIR, env=env, check=True)

    def sweep(self) -> None:
        self.step(6, "Barrido final acotado")
        for domain_id in self.project_domain_ids:
            self.delete_domain_security_groups(domain_id)
        if self.ssm.get_parameters(Names=[REVIEWER_EMAIL_PARAMETER_NAME])["Parameters"]:
            self.act(
                f"Eliminar parámetro {REVIEWER_EMAIL_PARAMETER_NAME} (correo del revisor, creado fuera de CDK)",
                self.ssm.delete_parameter,
                Name=REVIEWER_EMAIL_PARAMETER_NAME,
            )
        for group in self._paginate(self.logs, "describe_log_groups", "logGroups", logGroupNamePrefix="/aws/"):
            if is_own_log_group(group["logGroupName"]):
                self.act(f"Eliminar log group {group['logGroupName']}", self.logs.delete_log_group, logGroupName=group["logGroupName"])
        self._delete_project_job_log_streams()
        arns = self._tagged_resources()
        orphans, history, lineage = classify_remaining(arns)
        for arn in lineage:
            self._delete_lineage(arn)
        print(f"    Historial inmutable de jobs (sin costo, SageMaker no permite borrarlo): {len(history)}", flush=True)
        if orphans:
            heading = "antes de destruir" if self.dry_run else "que siguen existiendo"
            print(f"    Recursos con tags del proyecto {heading}: {len(orphans)}", flush=True)
            for arn in orphans:
                print(f"      - {arn}", flush=True)
        else:
            print("    Ningún recurso huérfano con tags del proyecto.", flush=True)

    def _tagged_resources(self) -> list[str]:
        filters = [{"Key": key, "Values": [DEFAULT_TAGS[key]]} for key in ("Project", "AutoCleanup")]
        return [
            item["ResourceARN"]
            for item in self._paginate(self.tagging, "get_resources", "ResourceTagMappingList", TagFilters=filters)
        ]

    def _project_job_names(self) -> set[str]:
        return {
            arn.rsplit("/", 1)[-1]
            for arn in self._tagged_resources()
            if sagemaker_resource_type(arn) in IMMUTABLE_HISTORY_TYPES
        }

    def _delete_project_job_log_streams(self) -> None:
        job_names = self._project_job_names()
        for group in SHARED_JOB_LOG_GROUPS:
            try:
                streams = self._paginate(self.logs, "describe_log_streams", "logStreams", logGroupName=group)
            except ClientError:
                continue
            for stream in streams:
                if stream["logStreamName"].split("/", 1)[0] in job_names:
                    self.act(
                        f"Eliminar log stream {group}:{stream['logStreamName']}",
                        self.logs.delete_log_stream,
                        logGroupName=group,
                        logStreamName=stream["logStreamName"],
                    )

    def _delete_lineage(self, arn: str) -> None:
        resource_type = sagemaker_resource_type(arn)
        name = arn.rsplit("/", 1)[-1]
        if resource_type == "experiment-trial-component":
            self.act(f"Eliminar trial component {name}", self.sagemaker.delete_trial_component, TrialComponentName=name)
        elif resource_type == "context":
            self.act(f"Eliminar contexto de linaje {name}", self.sagemaker.delete_context, ContextName=name)
        elif resource_type == "action":
            self.act(f"Eliminar acción de linaje {name}", self.sagemaker.delete_action, ActionName=name)
        elif resource_type == "artifact":
            self.act(f"Eliminar artefacto de linaje {name}", self.sagemaker.delete_artifact, ArtifactArn=arn)

    def _delete_apps_and_spaces(self, domain_id: str) -> None:
        apps = [
            app
            for app in self._paginate(self.sagemaker, "list_apps", "Apps", DomainIdEquals=domain_id)
            if app["Status"] not in ("Deleted", "Deleting")
        ]
        for app in apps:
            owner = {"SpaceName": app["SpaceName"]} if app.get("SpaceName") else {"UserProfileName": app["UserProfileName"]}
            self.act(
                f"Eliminar app {app['AppType']}/{app['AppName']}",
                self.sagemaker.delete_app,
                DomainId=domain_id,
                AppType=app["AppType"],
                AppName=app["AppName"],
                **owner,
            )
        if apps and not self.dry_run:
            self._wait_until(lambda: not [
                app for app in self._paginate(self.sagemaker, "list_apps", "Apps", DomainIdEquals=domain_id)
                if app["Status"] not in ("Deleted", "Failed")
            ])
        for space in self._paginate(self.sagemaker, "list_spaces", "Spaces", DomainIdEquals=domain_id):
            self.act(f"Eliminar space {space['SpaceName']}", self.sagemaker.delete_space, DomainId=domain_id, SpaceName=space["SpaceName"])

    def prepare_project_studio_domain(self) -> None:
        domains = [
            domain["DomainId"]
            for domain in self._paginate(self.sagemaker, "list_domains", "Domains")
            if domain["DomainName"] == STUDIO_DOMAIN_NAME and domain["Status"] not in ("Deleting", "Delete_Failed")
        ]
        self.project_domain_ids = domains
        for domain_id in domains:
            print(f"    Dominio {STUDIO_DOMAIN_NAME} ({domain_id}): apps y spaces impiden que CloudFormation lo borre", flush=True)
            self._delete_apps_and_spaces(domain_id)

    def delete_domain_security_groups(self, domain_id: str) -> None:
        names = [f"security-group-for-{direction}-nfs-{domain_id}" for direction in ("inbound", "outbound")]
        groups = self.ec2.describe_security_groups(Filters=[{"Name": "group-name", "Values": names}])["SecurityGroups"]
        for group in groups:
            if group["IpPermissions"]:
                self.act(
                    f"Revocar reglas de entrada de {group['GroupName']}",
                    self.ec2.revoke_security_group_ingress,
                    GroupId=group["GroupId"],
                    IpPermissions=group["IpPermissions"],
                )
            if group["IpPermissionsEgress"]:
                self.act(
                    f"Revocar reglas de salida de {group['GroupName']}",
                    self.ec2.revoke_security_group_egress,
                    GroupId=group["GroupId"],
                    IpPermissions=group["IpPermissionsEgress"],
                )
        for group in groups:
            self.act(f"Eliminar security group {group['GroupName']}", self.ec2.delete_security_group, GroupId=group["GroupId"])

    def _domain_exists(self, domain_id: str) -> bool:
        try:
            return self.sagemaker.describe_domain(DomainId=domain_id)["Status"] != "Deleted"
        except ClientError:
            return False

    def delete_studio_domain(self, domain_id: str) -> None:
        print(f"\n[extra] Dominio de SageMaker Studio {domain_id} (creado fuera de CDK)", flush=True)
        self._delete_apps_and_spaces(domain_id)
        profiles = self._paginate(self.sagemaker, "list_user_profiles", "UserProfiles", DomainIdEquals=domain_id)
        for profile in profiles:
            self.act(
                f"Eliminar perfil {profile['UserProfileName']}",
                self.sagemaker.delete_user_profile,
                DomainId=domain_id,
                UserProfileName=profile["UserProfileName"],
            )
        if profiles and not self.dry_run:
            self._wait_until(lambda: not self._paginate(self.sagemaker, "list_user_profiles", "UserProfiles", DomainIdEquals=domain_id))
        self.act(
            f"Eliminar dominio {domain_id} (incluido su EFS)",
            self.sagemaker.delete_domain,
            DomainId=domain_id,
            RetentionPolicy={"HomeEfsFileSystem": "Delete"},
        )
        if not self.dry_run:
            self._wait_until(lambda: not self._domain_exists(domain_id))
        self.delete_domain_security_groups(domain_id)
        print("    El rol de ejecución creado por Quick Setup no se borra: no pertenece al proyecto.", flush=True)

    @staticmethod
    def _wait_until(condition, attempts: int = 60) -> None:
        for _ in range(attempts):
            if condition():
                return
            time.sleep(POLL_SECONDS)
        raise RuntimeError("Tiempo de espera agotado")


def confirm(args: argparse.Namespace, destroyer: Destroyer) -> None:
    if args.dry_run or args.yes:
        return
    print(f"Se eliminarán TODOS los recursos de {STACK_NAME} en la cuenta {destroyer.account} ({destroyer.region}).")
    if input(f"Escribe {STACK_NAME} para confirmar: ").strip() != STACK_NAME:
        print("Cancelado.")
        sys.exit(1)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--skip-cdk", action="store_true")
    parser.add_argument("--studio-domain-id", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    destroyer = Destroyer(boto3.session.Session(), args.dry_run)
    print(f"Cuenta {destroyer.account} · región {destroyer.region}{' · DRY RUN' if args.dry_run else ''}", flush=True)
    confirm(args, destroyer)
    destroyer.delete_endpoint_resources()
    destroyer.delete_pipeline()
    destroyer.delete_model_packages()
    destroyer.empty_bucket()
    destroyer.cdk_destroy(args.skip_cdk)
    destroyer.sweep()
    if args.studio_domain_id:
        destroyer.delete_studio_domain(args.studio_domain_id)
    print("\nListo." if not args.dry_run else "\nDry run terminado: no se eliminó nada.", flush=True)


if __name__ == "__main__":
    main()
