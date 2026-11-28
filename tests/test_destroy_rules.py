import pytest

from scripts.destroy_all_resources import classify_remaining, is_own_log_group


@pytest.mark.parametrize(
    "name",
    [
        "/aws/lambda/ceca-prod-clinical-api-fn",
        "/aws/lambda/ceca-prod-stack-CustomS3AutoDeleteObjectsCustomRes-aQJKoFnZ7159",
        "/aws/sagemaker/Endpoints/ceca-prod-xception-endpoint",
    ],
)
def test_own_log_groups_are_deleted(name):
    assert is_own_log_group(name)


@pytest.mark.parametrize(
    "name",
    [
        "/aws/sagemaker/TrainingJobs",
        "/aws/sagemaker/ProcessingJobs",
        "/aws/lambda/otro-proyecto-fn",
        "/aws/sagemaker/Endpoints/otro-endpoint",
        "/aws/lambda/ceca-dev-clinical-api-fn",
    ],
)
def test_shared_and_foreign_log_groups_are_never_deleted(name):
    assert not is_own_log_group(name)


def test_remaining_resources_are_classified():
    arns = [
        "arn:aws:sagemaker:us-east-1:1:training-job/pipelines-abc-Train",
        "arn:aws:sagemaker:us-east-1:1:processing-job/pipelines-abc-Prep",
        "arn:aws:sagemaker:us-east-1:1:experiment-trial-component/pipelines-abc-Prep-aws-processing-job",
        "arn:aws:sagemaker:us-east-1:1:context/ceca-prod-xception-endpoint-1-aws-endpoint",
        "arn:aws:sagemaker:us-east-1:1:endpoint-config/ceca-prod-xception-epc-v1",
        "arn:aws:s3:::ceca-prod-data-1-us-east-1",
    ]
    orphans, history, lineage = classify_remaining(arns)
    assert len(history) == 2
    assert len(lineage) == 2
    assert orphans == arns[4:]
