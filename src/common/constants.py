import os
from types import MappingProxyType
from typing import Final, Mapping

IMG_HEIGHT: Final[int] = 224
IMG_WIDTH: Final[int] = 224
IMG_CHANNELS: Final[int] = 3
IMG_SIZE: Final[tuple[int, int]] = (IMG_HEIGHT, IMG_WIDTH)
INPUT_SHAPE: Final[tuple[int, int, int]] = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)
COLOR_MODE: Final[str] = "rgb"
RESIZE_INTERPOLATION: Final[str] = "nearest"
RESCALE_FACTOR: Final[float] = 1.0 / 255.0
VALID_IMAGE_EXTENSIONS: Final[tuple[str, ...]] = (".bmp", ".jpg", ".jpeg", ".png")

SEED: Final[int] = 42
TRAIN_FRACTION: Final[float] = 0.80
VALIDATION_SHARE_OF_HOLDOUT: Final[float] = 0.50

DEFAULT_EPOCHS: Final[int] = 10
DEFAULT_BATCH_SIZE: Final[int] = 16
DEFAULT_LEARNING_RATE: Final[float] = 1e-4
EARLY_STOPPING_PATIENCE: Final[int] = 5
GAUSSIAN_NOISE_STDDEV: Final[float] = 0.25
DENSE_UNITS: Final[int] = 512
DROPOUT_RATE: Final[float] = 0.25
TRAIN_AUGMENTATION: Final[Mapping[str, object]] = MappingProxyType(
    {
        "rotation_range": 20,
        "horizontal_flip": True,
        "vertical_flip": True,
        "zoom_range": 0.15,
    }
)

RAW_LABEL_PREFIX: Final[str] = "im_"
RAW_CATEGORIES: Final[tuple[str, ...]] = (
    "im_Dyskeratotic",
    "im_Koilocytotic",
    "im_Metaplastic",
    "im_Parabasal",
    "im_Superficial-Intermediate",
)
CLEAN_CLASS_NAMES: Final[tuple[str, ...]] = tuple(
    category.removeprefix(RAW_LABEL_PREFIX) for category in RAW_CATEGORIES
)
NUM_CLASSES: Final[int] = len(CLEAN_CLASS_NAMES)
IDX_TO_CLASS: Final[Mapping[int, str]] = MappingProxyType(dict(enumerate(CLEAN_CLASS_NAMES)))
CLASS_TO_IDX: Final[Mapping[str, int]] = MappingProxyType(
    {name: index for index, name in IDX_TO_CLASS.items()}
)

HIGH_RISK_CLASSES: Final[tuple[str, ...]] = ("Dyskeratotic", "Koilocytotic")
NORMAL_CLASSES: Final[tuple[str, ...]] = ("Parabasal", "Superficial-Intermediate")
CLINICAL_RISK_LEVEL: Final[Mapping[str, str]] = MappingProxyType(
    {
        "Dyskeratotic": "HIGH_RISK_ABNORMAL",
        "Koilocytotic": "HIGH_RISK_ABNORMAL",
        "Metaplastic": "BENIGN_REACTIVE",
        "Parabasal": "NORMAL_ATROPHIC",
        "Superficial-Intermediate": "NORMAL",
    }
)
PRIORITY_REVIEW_THRESHOLD: Final[float] = 0.30

MIN_ACCURACY: Final[float] = 0.85
MIN_DYSKERATOTIC_RECALL: Final[float] = 0.85
MIN_KOILOCYTOTIC_RECALL: Final[float] = 0.60

COUNTER_ID: Final[str] = "feedback_image_counter"
RETRAIN_SAMPLE_THRESHOLD: Final[int] = int(os.environ.get("RETRAIN_SAMPLE_THRESHOLD", "5"))

RAW_PREFIX: Final[str] = "raw/"
PROCESSED_PREFIX: Final[str] = "processed/"
LAB_INBOX_PREFIX: Final[str] = "lab-inbox/"
EVALUATION_PREFIX: Final[str] = "evaluation/"
ALLOWED_ANALYZE_PREFIXES: Final[tuple[str, ...]] = (LAB_INBOX_PREFIX,)
FEEDBACK_FILE_PREFIX: Final[str] = "feedback_"
CASE_ID_PATTERN: Final[str] = r"^[A-Za-z0-9-]{3,40}$"
PRESIGNED_URL_EXPIRATION_SECONDS: Final[int] = 300

TRAIN_MANIFEST_NAME: Final[str] = "train_manifest.csv"
VALIDATION_MANIFEST_NAME: Final[str] = "val_manifest.csv"
TEST_MANIFEST_NAME: Final[str] = "test_manifest.csv"
SPLIT_SUMMARY_NAME: Final[str] = "split_summary.json"
EVALUATION_REPORT_NAME: Final[str] = "evaluation.json"
TRAINING_HISTORY_NAME: Final[str] = "training_history.json"
KERAS_ARTIFACT_NAME: Final[str] = "best_xception_cervical.keras"
SAVED_MODEL_VERSION: Final[str] = "1"
CLASS_INDICES_NAME: Final[str] = "class_indices.json"

DEFAULT_BEDROCK_MODEL_ID: Final[str] = "us.anthropic.claude-sonnet-4-6"
BEDROCK_MODEL_ID: Final[str] = os.environ.get("BEDROCK_MODEL_ID", DEFAULT_BEDROCK_MODEL_ID)
INITIAL_ASSESSMENT_MAX_TOKENS: Final[int] = 1024
CHAT_MAX_TOKENS: Final[int] = 1024
BEDROCK_THINKING: Final[Mapping[str, str]] = MappingProxyType({"type": "disabled"})

ENDPOINT_DEFAULT_INSTANCE_TYPE: Final[str] = "ml.m5.large"
ENDPOINT_ALTERNATIVE_INSTANCE_TYPE: Final[str] = "ml.c5.large"
TRAINING_DEFAULT_INSTANCE_TYPE: Final[str] = "ml.g4dn.xlarge"
PROCESSING_INSTANCE_TYPE: Final[str] = "ml.m5.xlarge"
TENSORFLOW_FRAMEWORK_VERSION: Final[str] = "2.14.1"
TENSORFLOW_PY_VERSION: Final[str] = "py310"
SKLEARN_FRAMEWORK_VERSION: Final[str] = "1.2-1"

PROJECT_PREFIX: Final[str] = "ceca"
DEFAULT_ENV: Final[str] = "prod"
ENV_NAME: Final[str] = os.environ.get("ENV_NAME", DEFAULT_ENV)
PROJECT_TAG_VALUE: Final[str] = "cervical-cancer-mlops-aws"


def resource_name(component: str, resource_type: str) -> str:
    return f"{PROJECT_PREFIX}-{ENV_NAME}-{component}-{resource_type}"


def bucket_name(account_id: str, region: str) -> str:
    return f"{PROJECT_PREFIX}-{ENV_NAME}-data-{account_id}-{region}"


STACK_NAME: Final[str] = f"{PROJECT_PREFIX}-{ENV_NAME}-stack"
COUNTER_TABLE_NAME: Final[str] = resource_name("retrain-counter", "tbl")
DEPLOYMENTS_TABLE_NAME: Final[str] = resource_name("model-deployments", "tbl")
SAGEMAKER_EXEC_ROLE_NAME: Final[str] = resource_name("sagemaker-exec", "role")
RETRAIN_TRIGGER_ROLE_NAME: Final[str] = resource_name("retrain-trigger", "role")
CLINICAL_API_ROLE_NAME: Final[str] = resource_name("clinical-api", "role")
MODEL_DEPLOYER_ROLE_NAME: Final[str] = resource_name("model-deployer", "role")
MODEL_APPROVER_ROLE_NAME: Final[str] = resource_name("model-approver", "role")
MODEL_PACKAGE_GROUP_NAME: Final[str] = resource_name("xception", "pckg-grp")
PIPELINE_NAME: Final[str] = resource_name("xception", "pipeline")
ENDPOINT_NAME: Final[str] = resource_name("xception", "endpoint")
ENDPOINT_CONFIG_NAME: Final[str] = resource_name("xception", "epc")
MODEL_NAME: Final[str] = resource_name("xception", "model")
RETRAIN_TRIGGER_FUNCTION_NAME: Final[str] = resource_name("retrain-trigger", "fn")
CLINICAL_API_FUNCTION_NAME: Final[str] = resource_name("clinical-api", "fn")
MODEL_DEPLOYER_FUNCTION_NAME: Final[str] = resource_name("model-deployer", "fn")
MODEL_APPROVAL_RULE_NAME: Final[str] = resource_name("model-approved", "rule")
MODEL_NOTIFIER_ROLE_NAME: Final[str] = resource_name("model-notifier", "role")
MODEL_NOTIFIER_FUNCTION_NAME: Final[str] = resource_name("model-notifier", "fn")
PIPELINE_STATUS_RULE_NAME: Final[str] = resource_name("pipeline-status", "rule")
MODEL_REVIEW_TOPIC_NAME: Final[str] = resource_name("model-review", "topic")
REVIEWER_EMAIL_PARAMETER_NAME: Final[str] = f"/{PROJECT_PREFIX}-{ENV_NAME}/reviewer-email"
ENDPOINT_5XX_ALARM_NAME: Final[str] = resource_name("xception-5xx", "alarm")
ENDPOINT_LATENCY_ALARM_NAME: Final[str] = resource_name("xception-latency", "alarm")
ENDPOINT_LATENCY_ALARM_MICROSECONDS: Final[int] = 3_000_000
REST_API_NAME: Final[str] = resource_name("clinical", "rest-api")
API_STAGE_NAME: Final[str] = "v1"
GUARDRAIL_NAME: Final[str] = resource_name("clinical", "guardrail")
STUDIO_DOMAIN_NAME: Final[str] = resource_name("studio", "domain")
CLINICAL_DASHBOARD_NAME: Final[str] = resource_name("clinical", "dashboard")
CLINICAL_METRICS_NAMESPACE: Final[str] = f"{PROJECT_PREFIX}-{ENV_NAME}/ClinicalAssistant"
LOW_CONFIDENCE_THRESHOLD: Final[float] = 0.60
BEDROCK_PRICE_USD_PER_MTOK: Final[dict[str, float]] = {
    "inputTokens": 3.00,
    "outputTokens": 15.00,
    "cacheReadInputTokens": 0.30,
    "cacheWriteInputTokens": 3.75,
}
REVIEWER_PROFILE_NAME: Final[str] = "dr-revisor-01"

DEFAULT_TAGS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "Project": PROJECT_TAG_VALUE,
        "Environment": ENV_NAME,
        "ManagedBy": "aws-cdk",
        "Owner": "ml-engineering",
        "Workload": "cervical-cytology-cdss",
        "AutoCleanup": "true",
    }
)


def sagemaker_tags() -> list[dict[str, str]]:
    return [{"Key": key, "Value": value} for key, value in DEFAULT_TAGS.items()]


def clean_label(raw_label: str) -> str:
    return raw_label.removeprefix(RAW_LABEL_PREFIX)


def raw_label(clean_class_name: str) -> str:
    return f"{RAW_LABEL_PREFIX}{clean_class_name}"
