"""Deploy the app to AWS App Runner: push the image to ECR, create two IAM roles, create (or update) the service.

Usage: python scripts/deploy_apprunner.py      (needs Docker running, AWS credentials and S3_BUCKET in .env, and
                                               scripts/sync_s3.py already run)
Roles: patient-data-agent-apprunner-ecr lets App Runner pull the image; patient-data-agent-apprunner-instance is what the running
app uses to read the bucket and query Athena, so the container holds no AWS keys.
The Anthropic key and the app password are passed as environment variables of the service.
"""
import base64
import json
import os
import secrets
import subprocess
import time

from patient_data_agent.config import ATHENA_DATABASE, AWS_REGION, LLM_MODEL, ROOT, S3_BUCKET
from patient_data_agent.storage import aws_session

NAME = "patient-data-agent"
session = aws_session()
account = session.client("sts").get_caller_identity()["Account"]
iam, ecr, apprunner = session.client("iam"), session.client("ecr"), session.client("apprunner")


def push_image() -> str:
    try:
        ecr.create_repository(repositoryName=NAME)
    except ecr.exceptions.RepositoryAlreadyExistsException:
        pass
    auth = ecr.get_authorization_token()["authorizationData"][0]
    user, password = base64.b64decode(auth["authorizationToken"]).decode().split(":")
    registry = auth["proxyEndpoint"].removeprefix("https://")
    image = f"{registry}/{NAME}:latest"
    subprocess.run(["docker", "login", "-u", user, "--password-stdin", registry], input=password.encode(), check=True)
    subprocess.run(["docker", "build", "-t", image, str(ROOT)], check=True)
    subprocess.run(["docker", "push", image], check=True)
    # The previous build loses its tag and stays on disk as "<none>": remove those leftovers (other images are kept).
    subprocess.run(["docker", "image", "prune", "-f"], check=True)
    return image


def role(name: str, service: str, managed: str | None = None, inline: dict | None = None) -> str:
    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": service},
                                                      "Action": "sts:AssumeRole"}]}
    try:
        arn = iam.create_role(RoleName=name, AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
        time.sleep(10)  # new roles take a few seconds to be usable
    except iam.exceptions.EntityAlreadyExistsException:
        arn = iam.get_role(RoleName=name)["Role"]["Arn"]
    if managed:
        iam.attach_role_policy(RoleName=name, PolicyArn=managed)
    if inline:
        iam.put_role_policy(RoleName=name, PolicyName=name, PolicyDocument=json.dumps(inline))
    return arn


def app_password() -> str:
    password = os.getenv("APP_PASSWORD")
    if not password:  # first deploy: create one and keep it in the local .env (git-ignored) to share with reviewers
        password = secrets.token_urlsafe(9)
        with open(ROOT / ".env", "a", encoding="utf-8") as f:
            f.write(f"\nAPP_PASSWORD={password}\n")
    return password


def main():
    image = push_image()
    bucket = f"arn:aws:s3:::{S3_BUCKET}"
    access_role = role(f"{NAME}-apprunner-ecr", "build.apprunner.amazonaws.com",
                       managed="arn:aws:iam::aws:policy/service-role/AWSAppRunnerServicePolicyForECRAccess")
    instance_role = role(f"{NAME}-apprunner-instance", "tasks.apprunner.amazonaws.com", inline={
        "Version": "2012-10-17", "Statement": [
            {"Effect": "Allow", "Action": ["s3:ListBucket", "s3:GetBucketLocation"], "Resource": bucket},
            {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"], "Resource": f"{bucket}/*"},
            {"Effect": "Allow", "Action": ["athena:StartQueryExecution", "athena:GetQueryExecution",
                                           "athena:GetQueryResults", "athena:GetWorkGroup"], "Resource": "*"},
            {"Effect": "Allow", "Action": ["glue:GetDatabase", "glue:GetTable", "glue:GetPartitions"], "Resource": "*"}]})

    env = {"DATA_SOURCE": "s3", "SQL_BACKEND": "athena", "S3_BUCKET": S3_BUCKET, "AWS_REGION": AWS_REGION,
           "ATHENA_DATABASE": ATHENA_DATABASE, "LLM_PROVIDER": "anthropic", "LLM_MODEL": LLM_MODEL,
           "MAX_QUESTIONS": os.getenv("MAX_QUESTIONS", "30"), "APP_PASSWORD": app_password(),
           "ANTHROPIC_API_KEY": os.environ["ANTHROPIC_API_KEY"]}
    source = {"ImageRepository": {"ImageIdentifier": image, "ImageRepositoryType": "ECR",
                                  "ImageConfiguration": {"Port": "8501", "RuntimeEnvironmentVariables": env}},
              "AuthenticationConfiguration": {"AccessRoleArn": access_role}, "AutoDeploymentsEnabled": False}
    config = {"Cpu": "1 vCPU", "Memory": "2 GB", "InstanceRoleArn": instance_role}
    health = {"Protocol": "HTTP", "Path": "/_stcore/health"}

    existing = [s for s in apprunner.list_services()["ServiceSummaryList"] if s["ServiceName"] == NAME]
    for attempt in range(5):  # the access role can take a moment before App Runner accepts it
        try:
            if existing:
                arn = existing[0]["ServiceArn"]
                apprunner.update_service(ServiceArn=arn, SourceConfiguration=source, InstanceConfiguration=config)
            else:
                arn = apprunner.create_service(ServiceName=NAME, SourceConfiguration=source, InstanceConfiguration=config,
                                               HealthCheckConfiguration=health)["Service"]["ServiceArn"]
            break
        except apprunner.exceptions.InvalidRequestException:
            if attempt == 4:
                raise
            time.sleep(15)

    while (service := apprunner.describe_service(ServiceArn=arn)["Service"])["Status"] == "OPERATION_IN_PROGRESS":
        time.sleep(20)
    print(f"Status: {service['Status']}\nURL: https://{service['ServiceUrl']}\n(the app password is APP_PASSWORD in .env)")


if __name__ == "__main__":
    main()
