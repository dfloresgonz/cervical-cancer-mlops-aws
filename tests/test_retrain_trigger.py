from botocore.exceptions import ClientError

from common.constants import COUNTER_ID
from retraining.trigger_handler import client_request_token, handle_records


def record(count, threshold=5, event_id="a" * 32):
    return {
        "eventID": event_id,
        "eventName": "MODIFY",
        "dynamodb": {
            "NewImage": {
                "counter_id": {"S": COUNTER_ID},
                "validated_images_count": {"N": str(count)},
                "retrain_threshold": {"N": str(threshold)},
            }
        },
    }


class FakeSageMaker:
    def __init__(self, statuses=()):
        self.statuses = statuses
        self.started = []

    def list_pipeline_executions(self, **kwargs):
        return {
            "PipelineExecutionSummaries": [
                {"PipelineExecutionArn": f"arn:exec/{index}", "PipelineExecutionStatus": status}
                for index, status in enumerate(self.statuses)
            ]
        }

    def start_pipeline_execution(self, **kwargs):
        self.started.append(kwargs)
        return {"PipelineExecutionArn": "arn:exec/new"}


class FakeTable:
    def __init__(self, fail_condition=False):
        self.updates = []
        self.fail_condition = fail_condition

    def update_item(self, **kwargs):
        self.updates.append(kwargs)
        if self.fail_condition:
            raise ClientError({"Error": {"Code": "ConditionalCheckFailedException"}}, "UpdateItem")


def test_threshold_starts_pipeline_and_subtracts_threshold():
    sagemaker, table = FakeSageMaker(("Succeeded",)), FakeTable()
    result = handle_records([record(5)], sagemaker, table, "pipe")
    assert result["action"] == "started"
    assert len(sagemaker.started) == 1
    assert sagemaker.started[0]["PipelineName"] == "pipe"
    values = table.updates[0]["ExpressionAttributeValues"]
    assert values[":negative_threshold"] == -5
    assert table.updates[0]["ConditionExpression"] == "validated_images_count >= :threshold"


def test_below_threshold_does_nothing():
    sagemaker, table = FakeSageMaker(), FakeTable()
    assert handle_records([record(4)], sagemaker, table)["action"] == "skipped"
    assert sagemaker.started == [] and table.updates == []


def test_running_pipeline_is_not_started_twice():
    sagemaker, table = FakeSageMaker(("Executing",)), FakeTable()
    result = handle_records([record(6)], sagemaker, table)
    assert result["action"] == "skipped"
    assert sagemaker.started == []


def test_concurrent_reset_is_tolerated():
    result = handle_records([record(5)], FakeSageMaker(), FakeTable(fail_condition=True))
    assert result["action"] == "started"


def test_client_token_is_stable_and_valid_length():
    token = client_request_token("abc")
    assert token == client_request_token("abc")
    assert 32 <= len(token) <= 128
