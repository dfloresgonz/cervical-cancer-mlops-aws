import json
import re

import pytest

cdk = pytest.importorskip("aws_cdk")
assertions = pytest.importorskip("aws_cdk.assertions")

from common import constants
from infra.stacks.cervical_mlops_stack import GUARDRAIL_DENIED_TOPICS, CervicalMlopsStack


@pytest.fixture(scope="module")
def template():
    app = cdk.App()
    stack = CervicalMlopsStack(
        app,
        constants.STACK_NAME,
        env=cdk.Environment(account="123456789012", region="us-east-1"),
    )
    for key, value in constants.DEFAULT_TAGS.items():
        cdk.Tags.of(app).add(key, value)
    return assertions.Template.from_stack(stack)


def test_bucket_is_private_encrypted_and_named(template):
    template.has_resource_properties(
        "AWS::S3::Bucket",
        {
            "BucketName": f"ceca-{constants.ENV_NAME}-data-123456789012-us-east-1",
            "PublicAccessBlockConfiguration": {
                "BlockPublicAcls": True,
                "BlockPublicPolicy": True,
                "IgnorePublicAcls": True,
                "RestrictPublicBuckets": True,
            },
        },
    )


def test_counter_table_has_stream_and_on_demand(template):
    template.has_resource_properties(
        "AWS::DynamoDB::Table",
        {
            "TableName": constants.COUNTER_TABLE_NAME,
            "BillingMode": "PAY_PER_REQUEST",
            "StreamSpecification": {"StreamViewType": "NEW_AND_OLD_IMAGES"},
            "KeySchema": [{"AttributeName": "counter_id", "KeyType": "HASH"}],
        },
    )


def test_counter_seed_custom_resource_exists(template):
    template.resource_count_is("Custom::AWS", 1)


def test_sagemaker_role_and_model_package_group(template):
    template.has_resource_properties("AWS::IAM::Role", {"RoleName": constants.SAGEMAKER_EXEC_ROLE_NAME})
    template.has_resource_properties(
        "AWS::SageMaker::ModelPackageGroup",
        {"ModelPackageGroupName": constants.MODEL_PACKAGE_GROUP_NAME},
    )


def test_guardrail_has_all_denied_topics(template):
    template.has_resource_properties(
        "AWS::Bedrock::Guardrail",
        {
            "Name": constants.GUARDRAIL_NAME,
            "TopicPolicyConfig": {
                "TopicsConfig": [
                    assertions.Match.object_like({"Name": name, "Type": "DENY"})
                    for name, _, _ in GUARDRAIL_DENIED_TOPICS
                ]
            },
        },
    )
    template.resource_count_is("AWS::Bedrock::GuardrailVersion", 1)


def test_guardrail_topic_limits():
    for name, definition, examples in GUARDRAIL_DENIED_TOPICS:
        assert len(name) <= 100
        assert len(definition) <= 200
        assert 1 <= len(examples) <= 5
        assert all(len(example) <= 100 for example in examples)


def test_outputs_exist(template):
    for output in [
        "BucketName",
        "SageMakerExecutionRoleArn",
        "CounterTableName",
        "ModelPackageGroupName",
        "GuardrailId",
        "GuardrailVersion",
    ]:
        template.has_output(output, {})


def test_default_tags_applied(template):
    template.has_resource_properties(
        "AWS::DynamoDB::Table",
        {"Tags": assertions.Match.array_with([{"Key": "Project", "Value": "cervical-cancer-mlops-aws"}])},
    )


def test_model_approval_rule_targets_deployer(template):
    template.has_resource_properties(
        "AWS::Events::Rule",
        {
            "Name": constants.MODEL_APPROVAL_RULE_NAME,
            "EventPattern": {
                "source": ["aws.sagemaker"],
                "detail-type": ["SageMaker Model Package State Change"],
                "detail": {"ModelPackageGroupName": [constants.MODEL_PACKAGE_GROUP_NAME]},
            },
        },
    )
    template.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "FunctionName": constants.MODEL_DEPLOYER_FUNCTION_NAME,
            "Runtime": "python3.12",
            "Handler": "deployment.deploy_handler.handler",
        },
    )


def test_rollback_alarms_exist(template):
    for name in (constants.ENDPOINT_5XX_ALARM_NAME, constants.ENDPOINT_LATENCY_ALARM_NAME):
        template.has_resource_properties("AWS::CloudWatch::Alarm", {"AlarmName": name})


def test_clinical_topics_only_evaluate_input(template):
    from infra.stacks.cervical_mlops_stack import INPUT_ONLY_TOPICS

    guardrail = next(iter(template.find_resources("AWS::Bedrock::Guardrail").values()))
    topics = guardrail["Properties"]["TopicPolicyConfig"]["TopicsConfig"]
    for topic in topics:
        assert topic["InputEnabled"] is True
        assert topic["OutputEnabled"] is (topic["Name"] not in INPUT_ONLY_TOPICS)


def test_retrain_trigger_stream_is_filtered_to_counter_updates(template):
    mappings = template.find_resources("AWS::Lambda::EventSourceMapping")
    assert len(mappings) == 1
    properties = next(iter(mappings.values()))["Properties"]
    pattern = json.loads(properties["FilterCriteria"]["Filters"][0]["Pattern"])
    assert pattern == {"eventName": ["MODIFY"], "dynamodb": {"Keys": {"counter_id": {"S": [constants.COUNTER_ID]}}}}
    assert "numeric" not in json.dumps(pattern)
    assert properties["BatchSize"] == 1
    assert properties["MaximumRetryAttempts"] == 2


def test_rest_api_routes_and_throttling(template):
    resources = template.find_resources("AWS::ApiGateway::Resource")
    paths = {logical_id: resource["Properties"]["PathPart"] for logical_id, resource in resources.items()}
    routes = {
        f'{method["Properties"]["HttpMethod"]} /{paths[method["Properties"]["ResourceId"]["Ref"]]}'
        for method in template.find_resources("AWS::ApiGateway::Method").values()
    }
    assert routes == {
        "GET /lab-inbox",
        "POST /analyze",
        "POST /chat",
        "POST /feedback",
        "GET /retrain-status",
    }
    template.has_resource_properties(
        "AWS::ApiGateway::Stage",
        {
            "StageName": constants.API_STAGE_NAME,
            "MethodSettings": assertions.Match.array_with(
                [assertions.Match.object_like({"HttpMethod": "*", "ResourcePath": "/*", "ThrottlingRateLimit": 5, "ThrottlingBurstLimit": 10})]
            ),
        },
    )
    template.has_resource_properties(
        "AWS::ApiGateway::RestApi",
        {"Name": constants.REST_API_NAME, "EndpointConfiguration": {"Types": ["REGIONAL"]}},
    )
    for method in template.find_resources("AWS::ApiGateway::Method").values():
        integration = method["Properties"]["Integration"]
        assert integration["Type"] == "AWS_PROXY"
        assert integration["TimeoutInMillis"] == 29000


def test_clinical_api_can_invoke_only_the_configured_bedrock_model(template):
    statements = [
        statement
        for policy in template.find_resources("AWS::IAM::Policy").values()
        for statement in policy["Properties"]["PolicyDocument"]["Statement"]
        if statement["Action"] == "bedrock:InvokeModel"
    ]
    assert len(statements) == 1
    resources = json.dumps(statements[0]["Resource"])
    assert f"inference-profile/{constants.BEDROCK_MODEL_ID}" in resources
    assert "foundation-model/anthropic.claude-sonnet-4-6" in resources


def test_studio_domain_without_efs_and_reviewer_profile(template):
    template.has_resource_properties(
        "AWS::SageMaker::Domain",
        {
            "DomainName": constants.STUDIO_DOMAIN_NAME,
            "AuthMode": "IAM",
            "HomeEfsFileSystemCreation": "Disabled",
        },
    )
    template.has_resource_properties(
        "AWS::SageMaker::UserProfile", {"UserProfileName": constants.REVIEWER_PROFILE_NAME}
    )


def test_only_the_approver_role_can_approve_models(template):
    roles = template.find_resources("AWS::IAM::Role")
    approver_logical_ids = [
        logical_id for logical_id, role in roles.items()
        if role["Properties"].get("RoleName") == constants.MODEL_APPROVER_ROLE_NAME
    ]
    assert len(approver_logical_ids) == 1
    holders = []
    for policy in template.find_resources("AWS::IAM::Policy").values():
        for statement in policy["Properties"]["PolicyDocument"]["Statement"]:
            actions = statement["Action"] if isinstance(statement["Action"], list) else [statement["Action"]]
            if "sagemaker:UpdateModelPackage" in actions:
                holders.extend(role["Ref"] for role in policy["Properties"]["Roles"])
                assert "model-package/" + constants.MODEL_PACKAGE_GROUP_NAME + "/*" in json.dumps(statement["Resource"])
    assert holders == approver_logical_ids


def test_review_notifier_listens_to_pipeline_outcomes(template):
    template.has_resource_properties(
        "AWS::Events::Rule",
        {
            "Name": constants.PIPELINE_STATUS_RULE_NAME,
            "EventPattern": {
                "source": ["aws.sagemaker"],
                "detail-type": ["SageMaker Model Building Pipeline Execution Status Change"],
                "detail": {"currentPipelineExecutionStatus": ["Succeeded", "Failed"]},
            },
        },
    )
    template.has_resource_properties("AWS::SNS::Topic", {"TopicName": constants.MODEL_REVIEW_TOPIC_NAME})


def test_reviewer_email_comes_from_parameter_store_not_code(template):
    subscriptions = template.find_resources("AWS::SNS::Subscription")
    assert len(subscriptions) == 1
    subscription = next(iter(subscriptions.values()))["Properties"]
    assert subscription["Protocol"] == "email"
    assert "Ref" in subscription["Endpoint"]
    parameter = template.to_json()["Parameters"][subscription["Endpoint"]["Ref"]]
    assert parameter["Type"] == "AWS::SSM::Parameter::Value<String>"
    assert parameter["Default"] == constants.REVIEWER_EMAIL_PARAMETER_NAME
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", json.dumps(template.to_json()))


def test_clinical_dashboard_covers_custom_and_native_metrics(template):
    dashboards = template.find_resources("AWS::CloudWatch::Dashboard")
    assert len(dashboards) == 1
    properties = next(iter(dashboards.values()))["Properties"]
    assert properties["DashboardName"] == constants.CLINICAL_DASHBOARD_NAME
    body = json.dumps(properties["DashboardBody"])
    for expected in (
        constants.CLINICAL_METRICS_NAMESPACE,
        "BloqueosGuardrail",
        "CostoEstimadoUSD",
        "Acuerdo",
        "CorreccionesPorPar",
        "AWS/Bedrock/Guardrails",
        "CacheReadInputTokenCount",
        "AWS/Sagemaker/ModelBuildingPipeline",
        "Invocation5XXErrors",
        "AWS/ApiGateway",
    ):
        assert expected in body, expected
    template.has_output("ClinicalDashboardUrl", {})
