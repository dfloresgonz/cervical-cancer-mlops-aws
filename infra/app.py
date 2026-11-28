import os

import aws_cdk as cdk

from common.constants import DEFAULT_TAGS, STACK_NAME
from stacks.cervical_mlops_stack import CervicalMlopsStack


def build_app() -> cdk.App:
    app = cdk.App()
    CervicalMlopsStack(
        app,
        STACK_NAME,
        stack_name=STACK_NAME,
        env=cdk.Environment(
            account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
            region=os.environ.get("CDK_DEFAULT_REGION"),
        ),
    )
    for key, value in DEFAULT_TAGS.items():
        cdk.Tags.of(app).add(key, value)
    return app


if __name__ == "__main__":
    build_app().synth()
