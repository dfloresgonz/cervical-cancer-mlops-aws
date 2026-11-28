import pytest

from common.constants import ENDPOINT_NAME, MODEL_PACKAGE_GROUP_NAME
from deployment import deploy_handler
from deployment.endpoint_deployer import blue_green_deployment_config, deploy_model_package, versioned_names

PACKAGE_ARN = f"arn:aws:sagemaker:us-east-1:123456789012:model-package/{MODEL_PACKAGE_GROUP_NAME}/2"
ROLE_ARN = "arn:aws:iam::123456789012:role/test"


class FakeClientError(Exception):
    pass


class FakeExceptions:
    ClientError = FakeClientError


class FakeSageMaker:
    exceptions = FakeExceptions

    def __init__(self, endpoint=None, approval="Approved", existing=()):
        self.endpoint = endpoint
        self.approval = approval
        self.existing = set(existing)
        self.calls = []

    def describe_model_package(self, ModelPackageName):
        return {
            "ModelPackageArn": ModelPackageName,
            "ModelPackageVersion": 2,
            "ModelApprovalStatus": self.approval,
            "LastModifiedBy": {"UserProfileName": "medico-revisor"},
        }

    def _describe(self, name):
        if name not in self.existing:
            raise FakeClientError(f"Could not find {name}")
        return {}

    def describe_model(self, ModelName):
        return self._describe(ModelName)

    def describe_endpoint_config(self, EndpointConfigName):
        return self._describe(EndpointConfigName)

    def describe_endpoint(self, EndpointName):
        if self.endpoint is None:
            raise FakeClientError("Could not find endpoint")
        return self.endpoint

    def create_model(self, **kwargs):
        self.calls.append(("create_model", kwargs))

    def create_endpoint_config(self, **kwargs):
        self.calls.append(("create_endpoint_config", kwargs))

    def create_endpoint(self, **kwargs):
        self.calls.append(("create_endpoint", kwargs))

    def update_endpoint(self, **kwargs):
        self.calls.append(("update_endpoint", kwargs))


def approval_event(status="Approved", group=MODEL_PACKAGE_GROUP_NAME):
    return {
        "detail-type": "SageMaker Model Package State Change",
        "detail": {"ModelPackageGroupName": group, "ModelApprovalStatus": status, "ModelPackageArn": PACKAGE_ARN},
    }


class FakeDeploymentsTable:
    def __init__(self):
        self.items = {}

    def get_item(self, Key, ConsistentRead):
        item = self.items.get(Key["model_package_arn"])
        return {"Item": item} if item else {}

    def put_item(self, Item):
        self.items[Item["model_package_arn"]] = Item

    def delete_item(self, Key):
        self.items.pop(Key["model_package_arn"], None)


def deploy_calls(client):
    return [name for name, _ in client.calls if name in ("create_endpoint", "update_endpoint")]


def call_names(client):
    return [name for name, _ in client.calls]


def test_first_approval_creates_endpoint():
    client = FakeSageMaker()
    table = FakeDeploymentsTable()
    result = deploy_handler.handle_event(approval_event(), client, table, ROLE_ARN, "ml.m5.large")
    assert result["action"] == "created"
    assert result["approved_by"] == "medico-revisor"
    assert call_names(client) == ["create_model", "create_endpoint_config", "create_endpoint"]
    model_kwargs = client.calls[0][1]
    assert model_kwargs["PrimaryContainer"] == {"ModelPackageName": PACKAGE_ARN}
    assert model_kwargs["ModelName"] == versioned_names(2)[0]


def test_new_version_uses_blue_green_with_rollback():
    client = FakeSageMaker(endpoint={"EndpointConfigName": versioned_names(1)[1], "EndpointStatus": "InService"})
    table = FakeDeploymentsTable()
    result = deploy_handler.handle_event(approval_event(), client, table, ROLE_ARN, "ml.m5.large")
    assert result["action"] == "blue_green_update"
    name, kwargs = client.calls[-1]
    assert name == "update_endpoint"
    assert kwargs["EndpointName"] == ENDPOINT_NAME
    assert kwargs["EndpointConfigName"] == versioned_names(2)[1]
    assert kwargs["DeploymentConfig"] == blue_green_deployment_config()
    assert len(kwargs["DeploymentConfig"]["AutoRollbackConfiguration"]["Alarms"]) == 2


def test_duplicate_event_is_idempotent():
    model_name, config_name = versioned_names(2)
    client = FakeSageMaker(
        endpoint={"EndpointConfigName": config_name, "EndpointStatus": "InService"},
        existing={model_name, config_name},
    )
    result = deploy_model_package(client, PACKAGE_ARN, 2, ROLE_ARN)
    assert result.action == "already_deployed"
    assert client.calls == []


def test_endpoint_busy_raises_so_eventbridge_retries():
    client = FakeSageMaker(endpoint={"EndpointConfigName": versioned_names(1)[1], "EndpointStatus": "Updating"})
    table = FakeDeploymentsTable()
    with pytest.raises(RuntimeError):
        deploy_handler.handle_event(approval_event(), client, table, ROLE_ARN, "ml.m5.large")


@pytest.mark.parametrize("event", [approval_event(group="otro-grupo"), {"detail": {}}])
def test_foreign_events_are_skipped(event):
    client = FakeSageMaker()
    table = FakeDeploymentsTable()
    assert deploy_handler.handle_event(event, client, table, ROLE_ARN, "ml.m5.large")["action"] == "skipped"
    assert client.calls == []


def test_revoked_before_processing_is_skipped():
    client = FakeSageMaker(approval="Rejected")
    table = FakeDeploymentsTable()
    assert deploy_handler.handle_event(approval_event(), client, table, ROLE_ARN, "ml.m5.large")["action"] == "skipped"
    assert client.calls == []


def test_metadata_update_on_already_deployed_approval_does_not_redeploy():
    client = FakeSageMaker()
    table = FakeDeploymentsTable()
    deploy_handler.handle_event(approval_event(), client, table, ROLE_ARN, "ml.m5.large")
    client.endpoint = None
    client.calls.clear()
    result = deploy_handler.handle_event(approval_event(), client, table, ROLE_ARN, "ml.m5.large")
    assert result["action"] == "skipped"
    assert deploy_calls(client) == []


def test_rejection_clears_marker_and_reapproval_deploys_again():
    client = FakeSageMaker()
    table = FakeDeploymentsTable()
    deploy_handler.handle_event(approval_event(), client, table, ROLE_ARN, "ml.m5.large")
    assert table.items[PACKAGE_ARN]["approved_by"] == "medico-revisor"
    client.approval = "Rejected"
    result = deploy_handler.handle_event(approval_event(status="Rejected"), client, table, ROLE_ARN, "ml.m5.large")
    assert result["approval_marker_cleared"] is True
    assert table.items == {}
    client.approval = "Approved"
    client.endpoint = None
    client.calls.clear()
    assert deploy_handler.handle_event(approval_event(), client, table, ROLE_ARN, "ml.m5.large")["action"] == "created"


def test_failed_deployment_leaves_no_marker_so_retry_deploys():
    client = FakeSageMaker(endpoint={"EndpointConfigName": versioned_names(1)[1], "EndpointStatus": "Updating"})
    table = FakeDeploymentsTable()
    with pytest.raises(RuntimeError):
        deploy_handler.handle_event(approval_event(), client, table, ROLE_ARN, "ml.m5.large")
    assert table.items == {}
