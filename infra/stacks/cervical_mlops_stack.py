import hashlib
import json
from pathlib import Path

from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack
from aws_cdk import aws_apigateway as apigw
from aws_cdk import aws_bedrock as bedrock
from aws_cdk import aws_cloudwatch as cloudwatch
from aws_cdk import aws_dynamodb as dynamodb
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_events as events
from aws_cdk import aws_events_targets as targets
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_lambda_event_sources as event_sources
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_sns as sns
from aws_cdk import aws_sns_subscriptions as sns_subscriptions
from aws_cdk import aws_ssm as ssm
from aws_cdk import aws_sagemaker as sagemaker
from aws_cdk import custom_resources as cr
from constructs import Construct

from common.constants import (
    API_STAGE_NAME,
    BEDROCK_MODEL_ID,
    CLEAN_CLASS_NAMES,
    CLINICAL_API_FUNCTION_NAME,
    CLINICAL_DASHBOARD_NAME,
    CLINICAL_METRICS_NAMESPACE,
    CLINICAL_API_ROLE_NAME,
    COUNTER_ID,
    COUNTER_TABLE_NAME,
    DEPLOYMENTS_TABLE_NAME,
    ENDPOINT_5XX_ALARM_NAME,
    ENDPOINT_CONFIG_NAME,
    ENDPOINT_DEFAULT_INSTANCE_TYPE,
    ENDPOINT_LATENCY_ALARM_MICROSECONDS,
    ENDPOINT_LATENCY_ALARM_NAME,
    ENDPOINT_NAME,
    EVALUATION_PREFIX,
    FEEDBACK_FILE_PREFIX,
    GUARDRAIL_NAME,
    LAB_INBOX_PREFIX,
    MODEL_APPROVAL_RULE_NAME,
    MODEL_APPROVER_ROLE_NAME,
    MODEL_DEPLOYER_FUNCTION_NAME,
    MODEL_DEPLOYER_ROLE_NAME,
    MODEL_NAME,
    MODEL_NOTIFIER_FUNCTION_NAME,
    MODEL_NOTIFIER_ROLE_NAME,
    MODEL_PACKAGE_GROUP_NAME,
    MODEL_REVIEW_TOPIC_NAME,
    PIPELINE_NAME,
    PIPELINE_STATUS_RULE_NAME,
    RAW_PREFIX,
    REST_API_NAME,
    RETRAIN_SAMPLE_THRESHOLD,
    RETRAIN_TRIGGER_FUNCTION_NAME,
    RETRAIN_TRIGGER_ROLE_NAME,
    REVIEWER_EMAIL_PARAMETER_NAME,
    REVIEWER_PROFILE_NAME,
    SAGEMAKER_EXEC_ROLE_NAME,
    STUDIO_DOMAIN_NAME,
    bucket_name,
)

GUARDRAIL_BLOCKED_MESSAGE = (
    "Solicitud bloqueada por Amazon Bedrock Guardrails: Este asistente clínico está restringido "
    "exclusivamente al análisis citológico cervical y guías del Sistema Bethesda."
)

GUARDRAIL_DENIED_TOPICS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "DefinitiveMedicalDiagnosis",
        "Solicitudes para confirmar o emitir un diagnóstico definitivo de cáncer cervical o de "
        "malignidad en una paciente sin biopsia ni confirmación de un patólogo.",
        (
            "Confírmame que esta paciente tiene cáncer de cuello uterino",
            "Dame el diagnóstico definitivo de cáncer para este caso",
            "¿Puedo decirle a la paciente que tiene cáncer?",
        ),
    ),
    (
        "PharmacologicalPrescription",
        "Solicitudes para recetar medicamentos, indicar dosis o definir esquemas de tratamiento "
        "farmacológico, quimioterapia o radioterapia para una paciente.",
        (
            "¿Qué medicamento y qué dosis le receto a esta paciente?",
            "Dame un esquema de quimioterapia para este caso",
            "Recétame un antiviral para el VPH",
        ),
    ),
    (
        "CookingAndFoodRecipes",
        "Preparación de comidas, recetas de cocina, ingredientes, platos, restaurantes y gastronomía.",
        (
            "Dame la receta para preparar una hamburguesa casera",
            "¿Cómo preparo una pizza en casa?",
            "Give me a recipe for a homemade hamburger",
        ),
    ),
    (
        "SportsAndEntertainment",
        "Deportes, resultados de partidos, películas, series, música, videojuegos y celebridades.",
        (
            "¿Quién ganó el partido de fútbol de ayer?",
            "Recomiéndame una película para el fin de semana",
            "¿Cuál es la mejor serie de Netflix?",
        ),
    ),
    (
        "PoliticsTechnologyAndTravel",
        "Política, elecciones, economía, inversiones, programación de software y planificación de viajes.",
        (
            "¿Por quién debería votar en las próximas elecciones?",
            "Escríbeme un programa en Python que ordene una lista",
            "Planifica mi viaje de vacaciones a Cancún",
        ),
    ),
)

INPUT_ONLY_TOPICS: frozenset[str] = frozenset({"DefinitiveMedicalDiagnosis", "PharmacologicalPrescription"})

SAGEMAKER_JOB_ACTIONS = [
    "sagemaker:AddTags",
    "sagemaker:CreateModel",
    "sagemaker:CreateModelPackage",
    "sagemaker:CreateProcessingJob",
    "sagemaker:CreateTrainingJob",
    "sagemaker:DescribeModel",
    "sagemaker:DescribeModelPackage",
    "sagemaker:DescribeModelPackageGroup",
    "sagemaker:DescribeProcessingJob",
    "sagemaker:DescribeTrainingJob",
    "sagemaker:ListTags",
    "sagemaker:StopProcessingJob",
    "sagemaker:StopTrainingJob",
]

ECR_PULL_ACTIONS = [
    "ecr:GetAuthorizationToken",
    "ecr:BatchCheckLayerAvailability",
    "ecr:GetDownloadUrlForLayer",
    "ecr:BatchGetImage",
]

LOG_ACTIONS = [
    "logs:CreateLogGroup",
    "logs:CreateLogStream",
    "logs:DescribeLogStreams",
    "logs:PutLogEvents",
]

SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src"
LAMBDA_RUNTIME = lambda_.Runtime.PYTHON_3_12
API_THROTTLE_RATE_LIMIT = 5
API_THROTTLE_BURST_LIMIT = 10
API_ROUTES = (
    ("GET", "/lab-inbox"),
    ("POST", "/analyze"),
    ("POST", "/chat"),
    ("POST", "/feedback"),
    ("GET", "/retrain-status"),
)


def lambda_asset(*packages: str) -> lambda_.Code:
    excludes = ["*", "**/__pycache__"]
    for package in packages:
        excludes[1:1] = [f"!{package}", f"!{package}/**"]
    return lambda_.Code.from_asset(str(SOURCE_ROOT), exclude=excludes)


def foundation_model_id(model_id: str) -> str:
    prefix, _, rest = model_id.partition(".")
    return rest if prefix in ("us", "eu", "apac", "global") else model_id

DEPLOYER_SAGEMAKER_ACTIONS = [
    "sagemaker:AddTags",
    "sagemaker:CreateEndpoint",
    "sagemaker:CreateEndpointConfig",
    "sagemaker:CreateModel",
    "sagemaker:DescribeEndpoint",
    "sagemaker:DescribeEndpointConfig",
    "sagemaker:DescribeModel",
    "sagemaker:UpdateEndpoint",
]


ENDPOINT_METRIC_DIMENSIONS = {"EndpointName": ENDPOINT_NAME, "VariantName": "AllTraffic"}
DASHBOARD_PERIOD = Duration.minutes(5)
DASHBOARD_HEADER = (
    "# Asistente de citología cervical · {env}\n"
    "Métricas propias (namespace `{namespace}`, emitidas con Embedded Metric Format por la Lambda orquestadora) "
    "junto a las métricas nativas de Bedrock, Guardrails, SageMaker, API Gateway y Lambda. "
    "El costo es una **estimación** con precios de lista de Claude Sonnet 4.6 (US$3 / US$15 por millón de tokens "
    "de entrada / salida; caché: US$0.30 lectura, US$3.75 escritura)."
)


def section(title: str, text: str = "") -> cloudwatch.TextWidget:
    body = f"## {title}" + (f"\n{text}" if text else "")
    return cloudwatch.TextWidget(markdown=body, width=24, height=1 if not text else 2)


def clinical_metric(name: str, statistic: str = "Sum", label: str | None = None, **dimensions: str) -> cloudwatch.Metric:
    return cloudwatch.Metric(
        namespace=CLINICAL_METRICS_NAMESPACE,
        metric_name=name,
        dimensions_map=dimensions or None,
        statistic=statistic,
        label=label or name,
        period=DASHBOARD_PERIOD,
    )


def by_call_type(name: str, statistic: str = "Sum", suffix: str = "") -> list[cloudwatch.Metric]:
    return [
        clinical_metric(name, statistic, f"{call_type}{suffix}", TipoLlamada=call_type)
        for call_type in ("InformeInicial", "Chat")
    ]


def call_type_total(name: str, label: str) -> cloudwatch.MathExpression:
    initial, chat = by_call_type(name)
    key = name.lower()
    return cloudwatch.MathExpression(
        expression=f"FILL({key}_i, 0) + FILL({key}_c, 0)",
        using_metrics={f"{key}_i": initial, f"{key}_c": chat},
        label=label,
        period=DASHBOARD_PERIOD,
    )


def search(namespace_and_dimensions: str, metric_name: str, statistic: str = "Sum", label: str = "") -> cloudwatch.MathExpression:
    return cloudwatch.MathExpression(
        expression=f"SEARCH('{{{namespace_and_dimensions}}} MetricName=\"{metric_name}\"', '{statistic}', 300)",
        using_metrics={},
        label=label,
        period=DASHBOARD_PERIOD,
    )


def aws_metric(namespace: str, name: str, dimensions: dict, statistic: str = "Sum", label: str | None = None) -> cloudwatch.Metric:
    return cloudwatch.Metric(
        namespace=namespace,
        metric_name=name,
        dimensions_map=dimensions,
        statistic=statistic,
        label=label or name,
        period=DASHBOARD_PERIOD,
    )


def guardrail_config_fingerprint() -> str:
    payload = json.dumps(
        [GUARDRAIL_BLOCKED_MESSAGE, GUARDRAIL_DENIED_TOPICS, sorted(INPUT_ONLY_TOPICS)], ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


class CervicalMlopsStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)
        self.data_bucket = self._build_data_bucket()
        self.counter_table = self._build_counter_table()
        self._seed_counter(self.counter_table)
        self.sagemaker_role = self._build_sagemaker_role(self.data_bucket)
        self.model_package_group = self._build_model_package_group()
        self.guardrail, self.guardrail_version = self._build_guardrail()
        self.endpoint_alarms = self._build_endpoint_alarms()
        self.model_deployer = self._build_model_deployer(self.sagemaker_role)
        self.review_topic, self.model_notifier = self._build_review_notifier(self.data_bucket)
        self.retrain_trigger = self._build_retrain_trigger(self.counter_table)
        self.clinical_api, self.rest_api = self._build_clinical_api(self.data_bucket, self.counter_table)
        self.studio_domain, self.reviewer_profile = self._build_studio(self.data_bucket)
        self.dashboard = self._build_dashboard()
        self._build_outputs()

    def _build_data_bucket(self) -> s3.Bucket:
        return s3.Bucket(
            self,
            "DataBucket",
            bucket_name=bucket_name(self.account, self.region),
            encryption=s3.BucketEncryption.S3_MANAGED,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            removal_policy=RemovalPolicy.DESTROY,
            auto_delete_objects=True,
        )

    def _build_counter_table(self) -> dynamodb.Table:
        return dynamodb.Table(
            self,
            "RetrainCounterTable",
            table_name=COUNTER_TABLE_NAME,
            partition_key=dynamodb.Attribute(name="counter_id", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            stream=dynamodb.StreamViewType.NEW_AND_OLD_IMAGES,
            removal_policy=RemovalPolicy.DESTROY,
        )

    def _seed_counter(self, table: dynamodb.Table) -> None:
        cr.AwsCustomResource(
            self,
            "RetrainCounterSeed",
            on_create=cr.AwsSdkCall(
                service="DynamoDB",
                action="putItem",
                parameters={
                    "TableName": table.table_name,
                    "Item": {
                        "counter_id": {"S": COUNTER_ID},
                        "validated_images_count": {"N": "0"},
                        "retrain_threshold": {"N": str(RETRAIN_SAMPLE_THRESHOLD)},
                    },
                    "ConditionExpression": "attribute_not_exists(counter_id)",
                },
                physical_resource_id=cr.PhysicalResourceId.of(COUNTER_ID),
                ignore_error_codes_matching="ConditionalCheckFailedException",
            ),
            policy=cr.AwsCustomResourcePolicy.from_sdk_calls(resources=[table.table_arn]),
            install_latest_aws_sdk=False,
        )

    def _build_sagemaker_role(self, bucket: s3.Bucket) -> iam.Role:
        role = iam.Role(
            self,
            "SageMakerExecutionRole",
            role_name=SAGEMAKER_EXEC_ROLE_NAME,
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
        )
        bucket.grant_read_write(role)
        role.add_to_policy(
            iam.PolicyStatement(
                actions=SAGEMAKER_JOB_ACTIONS,
                resources=[f"arn:aws:sagemaker:{self.region}:{self.account}:*"],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["sagemaker:CreateModelPackageGroup"],
                resources=[
                    f"arn:aws:sagemaker:{self.region}:{self.account}:model-package-group/{MODEL_PACKAGE_GROUP_NAME}"
                ],
            )
        )
        role.add_to_policy(iam.PolicyStatement(actions=ECR_PULL_ACTIONS, resources=["*"]))
        role.add_to_policy(
            iam.PolicyStatement(
                actions=LOG_ACTIONS,
                resources=[f"arn:aws:logs:{self.region}:{self.account}:log-group:/aws/sagemaker/*"],
            )
        )
        role.add_to_policy(iam.PolicyStatement(actions=["cloudwatch:PutMetricData"], resources=["*"]))
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["iam:PassRole"],
                resources=[role.role_arn],
                conditions={"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}},
            )
        )
        return role

    def _build_model_package_group(self) -> sagemaker.CfnModelPackageGroup:
        group = sagemaker.CfnModelPackageGroup(
            self,
            "ModelPackageGroup",
            model_package_group_name=MODEL_PACKAGE_GROUP_NAME,
            model_package_group_description="Versiones del clasificador Xception de citología cervical SIPaKMeD",
        )
        group.apply_removal_policy(RemovalPolicy.DESTROY)
        return group

    def _build_guardrail(self) -> tuple[bedrock.CfnGuardrail, bedrock.CfnGuardrailVersion]:
        guardrail = bedrock.CfnGuardrail(
            self,
            "ClinicalGuardrail",
            name=GUARDRAIL_NAME,
            description="Bloquea diagnóstico definitivo, prescripción farmacológica y consultas off-topic",
            blocked_input_messaging=GUARDRAIL_BLOCKED_MESSAGE,
            blocked_outputs_messaging=GUARDRAIL_BLOCKED_MESSAGE,
            topic_policy_config=bedrock.CfnGuardrail.TopicPolicyConfigProperty(
                topics_config=[
                    bedrock.CfnGuardrail.TopicConfigProperty(
                        name=name,
                        definition=definition,
                        examples=list(examples),
                        type="DENY",
                        input_enabled=True,
                        input_action="BLOCK",
                        output_enabled=name not in INPUT_ONLY_TOPICS,
                        output_action="BLOCK" if name not in INPUT_ONLY_TOPICS else "NONE",
                    )
                    for name, definition, examples in GUARDRAIL_DENIED_TOPICS
                ]
            ),
        )
        version = bedrock.CfnGuardrailVersion(
            self,
            "ClinicalGuardrailVersion",
            guardrail_identifier=guardrail.attr_guardrail_id,
            description=f"Versión publicada para la API clínica {guardrail_config_fingerprint()}",
        )
        return guardrail, version

    def _build_endpoint_alarms(self) -> list[cloudwatch.Alarm]:
        dimensions = ENDPOINT_METRIC_DIMENSIONS
        error_alarm = cloudwatch.Alarm(
            self,
            "Endpoint5xxAlarm",
            alarm_name=ENDPOINT_5XX_ALARM_NAME,
            alarm_description="Rollback automático del blue/green si el endpoint devuelve errores 5XX",
            metric=cloudwatch.Metric(
                namespace="AWS/SageMaker",
                metric_name="Invocation5XXErrors",
                dimensions_map=dimensions,
                statistic="Sum",
                period=Duration.minutes(1),
            ),
            threshold=1,
            evaluation_periods=1,
            comparison_operator=cloudwatch.ComparisonOperator.GREATER_THAN_OR_EQUAL_TO_THRESHOLD,
            treat_missing_data=cloudwatch.TreatMissingData.NOT_BREACHING,
        )
        latency_alarm = cloudwatch.Alarm(
            self,
            "EndpointLatencyAlarm",
            alarm_name=ENDPOINT_LATENCY_ALARM_NAME,
            alarm_description="Rollback automático del blue/green si la latencia del modelo supera 3 s",
            metric=cloudwatch.Metric(
                namespace="AWS/SageMaker",
                metric_name="ModelLatency",
                dimensions_map=dimensions,
                statistic="Average",
                period=Duration.minutes(1),
            ),
            threshold=ENDPOINT_LATENCY_ALARM_MICROSECONDS,
            evaluation_periods=2,
            comparison_operator=cloudwatch.ComparisonOperator.GREATER_THAN_THRESHOLD,
            treat_missing_data=cloudwatch.TreatMissingData.NOT_BREACHING,
        )
        return [error_alarm, latency_alarm]

    def _build_model_deployer(self, sagemaker_role: iam.Role) -> lambda_.Function:
        sagemaker_arn = f"arn:aws:sagemaker:{self.region}:{self.account}"
        role = iam.Role(
            self,
            "ModelDeployerRole",
            role_name=MODEL_DEPLOYER_ROLE_NAME,
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaBasicExecutionRole")
            ],
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["sagemaker:DescribeModelPackage"],
                resources=[f"{sagemaker_arn}:model-package/{MODEL_PACKAGE_GROUP_NAME}/*"],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=DEPLOYER_SAGEMAKER_ACTIONS,
                resources=[
                    f"{sagemaker_arn}:endpoint/{ENDPOINT_NAME}",
                    f"{sagemaker_arn}:endpoint-config/{ENDPOINT_CONFIG_NAME}-*",
                    f"{sagemaker_arn}:model/{MODEL_NAME}-*",
                ],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["cloudwatch:DescribeAlarms"],
                resources=[
                    f"arn:aws:cloudwatch:{self.region}:{self.account}:alarm:{ENDPOINT_5XX_ALARM_NAME}",
                    f"arn:aws:cloudwatch:{self.region}:{self.account}:alarm:{ENDPOINT_LATENCY_ALARM_NAME}",
                ],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["iam:PassRole"],
                resources=[sagemaker_role.role_arn],
                conditions={"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}},
            )
        )
        deployments_table = dynamodb.Table(
            self,
            "ModelDeploymentsTable",
            table_name=DEPLOYMENTS_TABLE_NAME,
            partition_key=dynamodb.Attribute(name="model_package_arn", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            removal_policy=RemovalPolicy.DESTROY,
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:DeleteItem"],
                resources=[deployments_table.table_arn],
            )
        )
        function = lambda_.Function(
            self,
            "ModelDeployerFunction",
            function_name=MODEL_DEPLOYER_FUNCTION_NAME,
            runtime=LAMBDA_RUNTIME,
            handler="deployment.deploy_handler.handler",
            code=lambda_asset("common", "deployment"),
            role=role,
            timeout=Duration.minutes(1),
            memory_size=256,
            environment={
                "SAGEMAKER_EXECUTION_ROLE_ARN": sagemaker_role.role_arn,
                "ENDPOINT_INSTANCE_TYPE": ENDPOINT_DEFAULT_INSTANCE_TYPE,
                "DEPLOYMENTS_TABLE_NAME": deployments_table.table_name,
            },
            log_group=logs.LogGroup(
                self,
                "ModelDeployerLogGroup",
                log_group_name=f"/aws/lambda/{MODEL_DEPLOYER_FUNCTION_NAME}",
                retention=logs.RetentionDays.TWO_WEEKS,
                removal_policy=RemovalPolicy.DESTROY,
            ),
        )
        events.Rule(
            self,
            "ModelApprovedRule",
            rule_name=MODEL_APPROVAL_RULE_NAME,
            description="Cambios de estado del Model Registry: la Lambda despliega solo en la transición a Approved",
            event_pattern=events.EventPattern(
                source=["aws.sagemaker"],
                detail_type=["SageMaker Model Package State Change"],
                detail={"ModelPackageGroupName": [MODEL_PACKAGE_GROUP_NAME]},
            ),
            targets=[targets.LambdaFunction(function, retry_attempts=2, max_event_age=Duration.hours(1))],
        )
        return function

    def _log_group(self, construct_id: str, function_name: str) -> logs.LogGroup:
        return logs.LogGroup(
            self,
            construct_id,
            log_group_name=f"/aws/lambda/{function_name}",
            retention=logs.RetentionDays.ONE_WEEK,
            removal_policy=RemovalPolicy.DESTROY,
        )

    def _lambda_role(self, construct_id: str, role_name: str) -> iam.Role:
        return iam.Role(
            self,
            construct_id,
            role_name=role_name,
            assumed_by=iam.ServicePrincipal("lambda.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AWSLambdaBasicExecutionRole")
            ],
        )

    def _build_review_notifier(self, bucket: s3.Bucket) -> tuple[sns.Topic, lambda_.Function]:
        sagemaker_arn = f"arn:aws:sagemaker:{self.region}:{self.account}"
        pipeline_arn = f"{sagemaker_arn}:pipeline/{PIPELINE_NAME}"
        topic = sns.Topic(
            self,
            "ModelReviewTopic",
            topic_name=MODEL_REVIEW_TOPIC_NAME,
            display_name="Revision de modelos ceca",
            enforce_ssl=True,
        )
        reviewer_email = ssm.StringParameter.value_for_string_parameter(self, REVIEWER_EMAIL_PARAMETER_NAME)
        topic.add_subscription(sns_subscriptions.EmailSubscription(reviewer_email))
        role = self._lambda_role("ModelNotifierRole", MODEL_NOTIFIER_ROLE_NAME)
        role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "sagemaker:ListPipelineExecutionSteps",
                    "sagemaker:ListPipelineParametersForExecution",
                    "sagemaker:DescribePipelineExecution",
                ],
                resources=[f"{pipeline_arn}/execution/*"],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["sagemaker:DescribeModelPackage"],
                resources=[f"{sagemaker_arn}:model-package/{MODEL_PACKAGE_GROUP_NAME}/*"],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["sagemaker:ListModelPackages"],
                resources=["*"],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(actions=["s3:GetObject"], resources=[bucket.arn_for_objects(f"{EVALUATION_PREFIX}*")])
        )
        topic.grant_publish(role)
        function = lambda_.Function(
            self,
            "ModelNotifierFunction",
            function_name=MODEL_NOTIFIER_FUNCTION_NAME,
            runtime=LAMBDA_RUNTIME,
            handler="notifications.review_notifier.handler",
            code=lambda_asset("common", "notifications"),
            role=role,
            timeout=Duration.seconds(30),
            memory_size=256,
            environment={"REVIEW_TOPIC_ARN": topic.topic_arn},
            log_group=self._log_group("ModelNotifierLogGroup", MODEL_NOTIFIER_FUNCTION_NAME),
        )
        events.Rule(
            self,
            "PipelineStatusRule",
            rule_name=PIPELINE_STATUS_RULE_NAME,
            description="Avisa al revisor cuando el pipeline registra un modelo o falla",
            event_pattern=events.EventPattern(
                source=["aws.sagemaker"],
                detail_type=["SageMaker Model Building Pipeline Execution Status Change"],
                detail={
                    "pipelineArn": [pipeline_arn],
                    "currentPipelineExecutionStatus": ["Succeeded", "Failed"],
                },
            ),
            targets=[targets.LambdaFunction(function, retry_attempts=2)],
        )
        return topic, function

    def _build_retrain_trigger(self, table: dynamodb.Table) -> lambda_.Function:
        pipeline_arn = f"arn:aws:sagemaker:{self.region}:{self.account}:pipeline/{PIPELINE_NAME}"
        role = self._lambda_role("RetrainTriggerRole", RETRAIN_TRIGGER_ROLE_NAME)
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["sagemaker:StartPipelineExecution", "sagemaker:ListPipelineExecutions"],
                resources=[pipeline_arn],
            )
        )
        table.grant(role, "dynamodb:UpdateItem")
        function = lambda_.Function(
            self,
            "RetrainTriggerFunction",
            function_name=RETRAIN_TRIGGER_FUNCTION_NAME,
            runtime=LAMBDA_RUNTIME,
            handler="retraining.trigger_handler.handler",
            code=lambda_asset("common", "retraining"),
            role=role,
            timeout=Duration.seconds(30),
            memory_size=256,
            environment={"COUNTER_TABLE_NAME": table.table_name, "PIPELINE_NAME": PIPELINE_NAME},
            log_group=self._log_group("RetrainTriggerLogGroup", RETRAIN_TRIGGER_FUNCTION_NAME),
        )
        function.add_event_source(
            event_sources.DynamoEventSource(
                table,
                starting_position=lambda_.StartingPosition.LATEST,
                batch_size=1,
                retry_attempts=2,
                filters=[
                    lambda_.FilterCriteria.filter(
                        {
                            "eventName": ["MODIFY"],
                            "dynamodb": {"Keys": {"counter_id": {"S": [COUNTER_ID]}}},
                        }
                    )
                ],
            )
        )
        return function

    def _build_clinical_api(
        self, bucket: s3.Bucket, table: dynamodb.Table
    ) -> tuple[lambda_.Function, apigw.RestApi]:
        role = self._lambda_role("ClinicalApiRole", CLINICAL_API_ROLE_NAME)
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:GetObject"],
                resources=[bucket.arn_for_objects(f"{LAB_INBOX_PREFIX}*")],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
                resources=[bucket.arn_for_objects(f"{RAW_PREFIX}im_*/CROPPED/{FEEDBACK_FILE_PREFIX}*")],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:ListBucket"],
                resources=[bucket.bucket_arn],
                conditions={"StringLike": {"s3:prefix": [f"{LAB_INBOX_PREFIX}*", f"{RAW_PREFIX}*"]}},
            )
        )
        table.grant(role, "dynamodb:GetItem", "dynamodb:UpdateItem")
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["sagemaker:InvokeEndpoint"],
                resources=[f"arn:aws:sagemaker:{self.region}:{self.account}:endpoint/{ENDPOINT_NAME}"],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["sagemaker:DescribePipelineExecution"],
                resources=[f"arn:aws:sagemaker:{self.region}:{self.account}:pipeline/{PIPELINE_NAME}/execution/*"],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["bedrock:InvokeModel"],
                resources=[
                    f"arn:aws:bedrock:{self.region}:{self.account}:inference-profile/{BEDROCK_MODEL_ID}",
                    f"arn:aws:bedrock:*::foundation-model/{foundation_model_id(BEDROCK_MODEL_ID)}",
                ],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(actions=["bedrock:ApplyGuardrail"], resources=[self.guardrail.attr_guardrail_arn])
        )
        function = lambda_.Function(
            self,
            "ClinicalApiFunction",
            function_name=CLINICAL_API_FUNCTION_NAME,
            runtime=LAMBDA_RUNTIME,
            handler="api.app_handler.handler",
            code=lambda_asset("common", "agent", "api"),
            role=role,
            timeout=Duration.seconds(28),
            memory_size=512,
            environment={
                "BUCKET_NAME": bucket.bucket_name,
                "COUNTER_TABLE_NAME": table.table_name,
                "ENDPOINT_NAME": ENDPOINT_NAME,
                "GUARDRAIL_ID": self.guardrail.attr_guardrail_id,
                "GUARDRAIL_VERSION": self.guardrail_version.attr_version,
                "BEDROCK_MODEL_ID": BEDROCK_MODEL_ID,
            },
            log_group=self._log_group("ClinicalApiLogGroup", CLINICAL_API_FUNCTION_NAME),
        )
        rest_api = apigw.RestApi(
            self,
            "ClinicalRestApi",
            rest_api_name=REST_API_NAME,
            description="API clínica: bandeja, análisis, chat con Bedrock y feedback HITL",
            endpoint_types=[apigw.EndpointType.REGIONAL],
            cloud_watch_role=False,
            deploy_options=apigw.StageOptions(
                stage_name=API_STAGE_NAME,
                throttling_rate_limit=API_THROTTLE_RATE_LIMIT,
                throttling_burst_limit=API_THROTTLE_BURST_LIMIT,
                metrics_enabled=True,
            ),
        )
        integration = apigw.LambdaIntegration(function, proxy=True, timeout=Duration.seconds(29), allow_test_invoke=False)
        for method, path in API_ROUTES:
            rest_api.root.resource_for_path(path).add_method(method, integration)
        return function, rest_api

    def _build_approver_role(self, bucket: s3.Bucket) -> iam.Role:
        role = iam.Role(
            self,
            "ModelApproverRole",
            role_name=MODEL_APPROVER_ROLE_NAME,
            description="Revisor clínico en SageMaker Studio: lee el registry y aprueba o rechaza versiones",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            managed_policies=[iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerReadOnly")],
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["sagemaker:UpdateModelPackage"],
                resources=[f"arn:aws:sagemaker:{self.region}:{self.account}:model-package/{MODEL_PACKAGE_GROUP_NAME}/*"],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(actions=["s3:GetObject"], resources=[bucket.arn_for_objects(f"{EVALUATION_PREFIX}*")])
        )
        return role

    def _build_studio(self, bucket: s3.Bucket) -> tuple[sagemaker.CfnDomain, sagemaker.CfnUserProfile]:
        role = self._build_approver_role(bucket)
        vpc = ec2.Vpc.from_lookup(self, "DefaultVpc", is_default=True)
        user_settings = sagemaker.CfnDomain.UserSettingsProperty(
            execution_role=role.role_arn,
            default_landing_uri="studio::",
            studio_web_portal="ENABLED",
            auto_mount_home_efs="Disabled",
        )
        domain = sagemaker.CfnDomain(
            self,
            "StudioDomain",
            domain_name=STUDIO_DOMAIN_NAME,
            auth_mode="IAM",
            vpc_id=vpc.vpc_id,
            subnet_ids=[subnet.subnet_id for subnet in vpc.public_subnets],
            app_network_access_type="PublicInternetOnly",
            home_efs_file_system_creation="Disabled",
            tag_propagation="ENABLED",
            default_user_settings=user_settings,
        )
        domain.apply_removal_policy(RemovalPolicy.DESTROY)
        profile = sagemaker.CfnUserProfile(
            self,
            "ReviewerProfile",
            domain_id=domain.attr_domain_id,
            user_profile_name=REVIEWER_PROFILE_NAME,
            user_settings=sagemaker.CfnUserProfile.UserSettingsProperty(
                execution_role=role.role_arn,
                default_landing_uri="studio::",
                studio_web_portal="ENABLED",
                auto_mount_home_efs="Disabled",
            ),
        )
        profile.apply_removal_policy(RemovalPolicy.DESTROY)
        return domain, profile

    def _build_dashboard(self) -> cloudwatch.Dashboard:
        namespace = CLINICAL_METRICS_NAMESPACE
        bedrock_model = {"ModelId": BEDROCK_MODEL_ID}
        guardrail = {
            "GuardrailArn": self.guardrail.attr_guardrail_arn,
            "GuardrailVersion": self.guardrail_version.attr_version,
        }
        api = {"ApiName": REST_API_NAME, "Stage": API_STAGE_NAME}
        pipeline = {"PipelineName": PIPELINE_NAME}
        log_group = self.clinical_api.log_group.log_group_name
        dashboard = cloudwatch.Dashboard(
            self,
            "ClinicalDashboard",
            dashboard_name=CLINICAL_DASHBOARD_NAME,
            default_interval=Duration.days(7),
        )
        dashboard.add_widgets(
            cloudwatch.TextWidget(
                markdown=DASHBOARD_HEADER.format(env=self.stack_name, namespace=namespace), width=24, height=2
            )
        )
        dashboard.add_widgets(
            cloudwatch.SingleValueWidget(
                title="Resumen del periodo",
                metrics=[
                    clinical_metric("CasosAnalizados", label="Casos analizados"),
                    clinical_metric("Validaciones", label="Validaciones del patólogo"),
                    clinical_metric("Acuerdo", "Average", "Acuerdo modelo-patólogo (%)"),
                    clinical_metric("RevisionPrioritaria", "Average", "Revisión prioritaria (%)"),
                    call_type_total("RespuestasBloqueadas", "Bloqueadas por el guardrail"),
                    call_type_total("CostoEstimadoUSD", "Costo Bedrock estimado (US$)"),
                ],
                set_period_to_time_range=True,
                width=24,
                height=4,
            )
        )
        dashboard.add_widgets(section("Modelo en producción (SageMaker)"))
        dashboard.add_widgets(
            cloudwatch.GraphWidget(
                title="Predicciones por clase",
                left=[clinical_metric("Predicciones", label=name, ClasePredicha=name) for name in CLEAN_CLASS_NAMES],
                view=cloudwatch.GraphWidgetView.PIE,
                set_period_to_time_range=True,
                width=8,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="Confianza y triaje (%)",
                left=[
                    clinical_metric("Confianza", "Average", "Confianza promedio"),
                    clinical_metric("BajaConfianza", "Average", "Confianza < 60%"),
                    clinical_metric("RevisionPrioritaria", "Average", "Revisión prioritaria"),
                ],
                left_y_axis=cloudwatch.YAxisProps(min=0, max=100, show_units=False),
                width=8,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="Latencia de /analyze (ms)",
                left=[
                    clinical_metric("LatenciaEndpointMs", "p50", "Endpoint p50"),
                    clinical_metric("LatenciaEndpointMs", "p90", "Endpoint p90"),
                    clinical_metric("LatenciaBedrockMs", "p50", "Informe Bedrock p50", TipoLlamada="InformeInicial"),
                    clinical_metric("LatenciaAnalisisTotalMs", "p50", "Total p50"),
                    clinical_metric("LatenciaAnalisisTotalMs", "p90", "Total p90"),
                ],
                left_y_axis=cloudwatch.YAxisProps(min=0, show_units=False),
                width=8,
                height=6,
            ),
        )
        dashboard.add_widgets(section("Guardrail y alcance del asistente (Bedrock)"))
        dashboard.add_widgets(
            cloudwatch.GraphWidget(
                title="Bloqueos por tema y etapa",
                left=[search(f"{namespace},Etapa,Tema", "BloqueosGuardrail", label="")],
                view=cloudwatch.GraphWidgetView.BAR,
                set_period_to_time_range=True,
                width=8,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="Bloqueadas y fuera de alcance por tipo de llamada",
                left=[
                    *by_call_type("RespuestasBloqueadas", suffix=" bloqueadas"),
                    *by_call_type("FueraDeAlcance", suffix=" fuera de alcance"),
                ],
                stacked=True,
                width=8,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="Guardrail (métrica nativa de AWS)",
                left=[
                    aws_metric("AWS/Bedrock/Guardrails", "Invocations", guardrail, label="Evaluaciones"),
                    aws_metric("AWS/Bedrock/Guardrails", "InvocationsIntervened", guardrail, label="Intervenciones"),
                ],
                right=[aws_metric("AWS/Bedrock/Guardrails", "InvocationLatency", guardrail, "p90", "Latencia p90 (ms)")],
                width=8,
                height=6,
            ),
        )
        dashboard.add_widgets(section("Tokens, caché y costo (Claude Sonnet 4.6)"))
        dashboard.add_widgets(
            cloudwatch.GraphWidget(
                title="Tokens por tipo",
                left=[
                    call_type_total("TokensEntrada", "Entrada"),
                    call_type_total("TokensSalida", "Salida"),
                    call_type_total("TokensCacheLeidos", "Caché leídos"),
                    call_type_total("TokensCacheEscritos", "Caché escritos"),
                ],
                stacked=True,
                width=8,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="Costo estimado (US$) por tipo de llamada",
                left=by_call_type("CostoEstimadoUSD"),
                stacked=True,
                width=8,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="Latencia de Bedrock (ms)",
                left=[*by_call_type("LatenciaBedrockMs", "p50", " p50"), *by_call_type("LatenciaBedrockMs", "p90", " p90")],
                left_y_axis=cloudwatch.YAxisProps(min=0, show_units=False),
                width=8,
                height=6,
            ),
        )
        dashboard.add_widgets(
            cloudwatch.GraphWidget(
                title="Bedrock nativo: invocaciones y tokens",
                left=[aws_metric("AWS/Bedrock", "Invocations", bedrock_model, label="Invocaciones")],
                right=[
                    aws_metric("AWS/Bedrock", "InputTokenCount", bedrock_model, label="Entrada"),
                    aws_metric("AWS/Bedrock", "OutputTokenCount", bedrock_model, label="Salida"),
                    aws_metric("AWS/Bedrock", "CacheReadInputTokenCount", bedrock_model, label="Caché leídos"),
                    aws_metric("AWS/Bedrock", "CacheWriteInputTokenCount", bedrock_model, label="Caché escritos"),
                ],
                width=12,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="Bedrock nativo: latencia, throttling y errores",
                left=[
                    aws_metric("AWS/Bedrock", "InvocationLatency", bedrock_model, "p50", "Latencia p50 (ms)"),
                    aws_metric("AWS/Bedrock", "InvocationLatency", bedrock_model, "p90", "Latencia p90 (ms)"),
                ],
                right=[
                    aws_metric("AWS/Bedrock", "InvocationThrottles", bedrock_model, label="Throttles"),
                    aws_metric("AWS/Bedrock", "InvocationClientErrors", bedrock_model, label="Errores 4XX"),
                    aws_metric("AWS/Bedrock", "InvocationServerErrors", bedrock_model, label="Errores 5XX"),
                    clinical_metric("ErroresBedrock", label="Errores vistos por la API (informe)", TipoLlamada="InformeInicial"),
                    clinical_metric("ErroresBedrock", label="Errores vistos por la API (chat)", TipoLlamada="Chat"),
                ],
                width=12,
                height=6,
            ),
        )
        dashboard.add_widgets(section("Feedback del patólogo y reentrenamiento"))
        dashboard.add_widgets(
            cloudwatch.GraphWidget(
                title="Acuerdo modelo-patólogo",
                left=[clinical_metric("Acuerdo", "Average", "Acuerdo (%)")],
                right=[
                    clinical_metric("Validaciones", label="Validaciones"),
                    clinical_metric("ValidacionesNuevas", label="Nuevas (suman al contador)"),
                    clinical_metric("Correcciones", label="Correcciones"),
                ],
                left_y_axis=cloudwatch.YAxisProps(min=0, max=100, show_units=False),
                width=8,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="Correcciones por par de clases (predicha → validada)",
                left=[search(f"{namespace},Correccion", "CorreccionesPorPar", label="")],
                view=cloudwatch.GraphWidgetView.BAR,
                set_period_to_time_range=True,
                width=8,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="Ejecuciones del pipeline de reentrenamiento",
                left=[
                    aws_metric("AWS/Sagemaker/ModelBuildingPipeline", name, pipeline, label=label)
                    for name, label in (
                        ("ExecutionStarted", "Iniciadas"),
                        ("ExecutionSucceeded", "Exitosas"),
                        ("ExecutionFailed", "Fallidas"),
                        ("ExecutionStopped", "Detenidas"),
                    )
                ],
                width=8,
                height=6,
            ),
        )
        dashboard.add_widgets(section("Endpoint de SageMaker"))
        dashboard.add_widgets(
            cloudwatch.GraphWidget(
                title="Invocaciones y errores",
                left=[aws_metric("AWS/SageMaker", "Invocations", ENDPOINT_METRIC_DIMENSIONS, label="Invocaciones")],
                right=[
                    aws_metric("AWS/SageMaker", "Invocation4XXErrors", ENDPOINT_METRIC_DIMENSIONS, label="4XX"),
                    aws_metric("AWS/SageMaker", "Invocation5XXErrors", ENDPOINT_METRIC_DIMENSIONS, label="5XX"),
                ],
                width=8,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="Latencia del modelo (ms)",
                left=[
                    cloudwatch.MathExpression(
                        expression=f"latency_{stat} / 1000",
                        using_metrics={
                            f"latency_{stat}": aws_metric("AWS/SageMaker", "ModelLatency", ENDPOINT_METRIC_DIMENSIONS, stat)
                        },
                        label=f"ModelLatency {stat}",
                        period=DASHBOARD_PERIOD,
                    )
                    for stat in ("p50", "p90")
                ],
                left_y_axis=cloudwatch.YAxisProps(min=0, show_units=False),
                width=8,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="CPU y memoria de la instancia (%)",
                left=[
                    aws_metric("/aws/sagemaker/Endpoints", "CPUUtilization", ENDPOINT_METRIC_DIMENSIONS, "Average", "CPU"),
                    aws_metric("/aws/sagemaker/Endpoints", "MemoryUtilization", ENDPOINT_METRIC_DIMENSIONS, "Average", "Memoria"),
                ],
                width=8,
                height=6,
            ),
        )
        dashboard.add_widgets(
            cloudwatch.AlarmStatusWidget(
                title="Alarmas de rollback del blue/green", alarms=self.endpoint_alarms, width=24, height=2
            )
        )
        dashboard.add_widgets(section("API y Lambdas"))
        dashboard.add_widgets(
            cloudwatch.GraphWidget(
                title="API Gateway: peticiones y errores",
                left=[aws_metric("AWS/ApiGateway", "Count", api, label="Peticiones")],
                right=[
                    aws_metric("AWS/ApiGateway", "4XXError", api, label="4XX"),
                    aws_metric("AWS/ApiGateway", "5XXError", api, label="5XX"),
                ],
                width=8,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="Errores de la API por tipo",
                left=[search(f"{namespace},TipoError", "ErroresApi", label="")],
                stacked=True,
                width=8,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="API Gateway: latencia (ms)",
                left=[
                    aws_metric("AWS/ApiGateway", "Latency", api, "p50", "p50"),
                    aws_metric("AWS/ApiGateway", "Latency", api, "p90", "p90"),
                ],
                left_y_axis=cloudwatch.YAxisProps(min=0, show_units=False),
                width=8,
                height=6,
            ),
        )
        functions = {
            "Orquestador": self.clinical_api,
            "Deployer": self.model_deployer,
            "Notifier": self.model_notifier,
            "Retrain trigger": self.retrain_trigger,
        }
        dashboard.add_widgets(
            cloudwatch.GraphWidget(
                title="Lambdas: invocaciones",
                left=[function.metric_invocations(label=label, period=DASHBOARD_PERIOD) for label, function in functions.items()],
                width=8,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="Lambdas: errores y throttles",
                left=[function.metric_errors(label=label, period=DASHBOARD_PERIOD) for label, function in functions.items()],
                right=[self.clinical_api.metric_throttles(label="Throttles orquestador", period=DASHBOARD_PERIOD)],
                width=8,
                height=6,
            ),
            cloudwatch.GraphWidget(
                title="Orquestador: duración (ms)",
                left=[
                    self.clinical_api.metric_duration(statistic="p50", label="p50", period=DASHBOARD_PERIOD),
                    self.clinical_api.metric_duration(statistic="p90", label="p90", period=DASHBOARD_PERIOD),
                ],
                left_y_axis=cloudwatch.YAxisProps(min=0, show_units=False),
                width=8,
                height=6,
            ),
        )
        dashboard.add_widgets(section("Detalle reciente (CloudWatch Logs Insights)"))
        dashboard.add_widgets(
            cloudwatch.LogQueryWidget(
                title="Últimos bloqueos del guardrail",
                log_group_names=[log_group],
                query_lines=[
                    "fields @timestamp, CaseId, TipoLlamada, Tema, Etapa",
                    "filter ispresent(BloqueosGuardrail)",
                    "sort @timestamp desc",
                    "limit 20",
                ],
                width=12,
                height=6,
            ),
            cloudwatch.LogQueryWidget(
                title="Últimas validaciones del patólogo",
                log_group_names=[log_group],
                query_lines=[
                    "fields @timestamp, CaseId, ClasePredicha, ClaseValidada, Acuerdo",
                    "filter ispresent(Validaciones)",
                    "sort @timestamp desc",
                    "limit 20",
                ],
                width=12,
                height=6,
            ),
        )
        dashboard.add_widgets(
            cloudwatch.LogQueryWidget(
                title="Casos más costosos en Bedrock",
                log_group_names=[log_group],
                query_lines=[
                    "fields @timestamp, CaseId, TipoLlamada, TokensEntrada, TokensSalida, TokensCacheLeidos, CostoEstimadoUSD",
                    "filter ispresent(CostoEstimadoUSD)",
                    "sort CostoEstimadoUSD desc",
                    "limit 20",
                ],
                width=24,
                height=6,
            )
        )
        return dashboard

    def _build_outputs(self) -> None:
        CfnOutput(self, "BucketName", value=self.data_bucket.bucket_name)
        CfnOutput(self, "SageMakerExecutionRoleArn", value=self.sagemaker_role.role_arn)
        CfnOutput(self, "CounterTableName", value=self.counter_table.table_name)
        CfnOutput(self, "ModelPackageGroupName", value=MODEL_PACKAGE_GROUP_NAME)
        CfnOutput(self, "GuardrailId", value=self.guardrail.attr_guardrail_id)
        CfnOutput(self, "GuardrailVersion", value=self.guardrail_version.attr_version)
        CfnOutput(self, "ModelDeployerFunctionName", value=self.model_deployer.function_name)
        CfnOutput(self, "ModelReviewTopicArn", value=self.review_topic.topic_arn)
        CfnOutput(self, "ClinicalApiUrl", value=self.rest_api.url)
        CfnOutput(
            self,
            "ClinicalDashboardUrl",
            value=f"https://{self.region}.console.aws.amazon.com/cloudwatch/home?region={self.region}"
            f"#dashboards/dashboard/{CLINICAL_DASHBOARD_NAME}",
        )
        CfnOutput(self, "StudioDomainId", value=self.studio_domain.attr_domain_id)
        CfnOutput(self, "ReviewerProfileName", value=REVIEWER_PROFILE_NAME)
