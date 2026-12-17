"""Run scripts/train.py as a SageMaker training job, in the same image as the app.

Usage: python scripts/train_sagemaker.py [--push]   (--push rebuilds and pushes the image first; needs Docker)
SageMaker copies s3://<bucket>/raw/ into the container, runs train.py, and uploads what it writes to /opt/ml/model
to s3://<bucket>/sagemaker-output/<job>/output/model.tar.gz.
"""
import sys
import time

from deploy_apprunner import NAME, S3_BUCKET, push_image, role, session

sm, ecr = session.client("sagemaker"), session.client("ecr")
INSTANCE_TYPES = ["ml.m5.large", "ml.m5.xlarge", "ml.m4.xlarge", "ml.c5.xlarge", "ml.t3.medium"]


def main():
    image = push_image() if "--push" in sys.argv else ecr.describe_repositories(repositoryNames=[NAME])["repositories"][0]["repositoryUri"] + ":latest"
    bucket = f"arn:aws:s3:::{S3_BUCKET}"
    repo = ecr.describe_repositories(repositoryNames=[NAME])["repositories"][0]["repositoryArn"]
    execution_role = role(f"{NAME}-sagemaker", "sagemaker.amazonaws.com", inline={
        "Version": "2012-10-17", "Statement": [
            {"Effect": "Allow", "Action": ["s3:ListBucket"], "Resource": bucket},
            {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"], "Resource": f"{bucket}/*"},
            {"Effect": "Allow", "Action": "ecr:GetAuthorizationToken", "Resource": "*"},
            {"Effect": "Allow", "Action": ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"], "Resource": repo},
            {"Effect": "Allow", "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents",
                                           "logs:DescribeLogStreams", "cloudwatch:PutMetricData"], "Resource": "*"}]})
    for instance in INSTANCE_TYPES:  # new accounts start with a quota of 0 for some instance types
        job = f"{NAME}-train-{time.strftime('%Y%m%d-%H%M%S')}"
        try:
            start(job, image, execution_role, instance)
            break
        except sm.exceptions.ResourceLimitExceeded:
            print(f"No quota for {instance}, trying the next type", flush=True)
    else:
        raise SystemExit("No training instance type has quota on this account (request one in Service Quotas)")
    print(f"Started {job} on {instance}", flush=True)
    while (info := sm.describe_training_job(TrainingJobName=job))["TrainingJobStatus"] in ("InProgress", "Stopping"):
        print(f"  {info['SecondaryStatus']}", flush=True)
        time.sleep(30)
    print(f"{info['TrainingJobStatus']}: {info.get('FailureReason', '')}")
    if info["TrainingJobStatus"] == "Completed":
        print(f"Model: {info['ModelArtifacts']['S3ModelArtifacts']}  (billable seconds: {info.get('BillableTimeInSeconds')})")


def start(job: str, image: str, execution_role: str, instance: str):
    sm.create_training_job(
        TrainingJobName=job, RoleArn=execution_role,
        AlgorithmSpecification={"TrainingImage": image, "TrainingInputMode": "File",
                                "ContainerEntrypoint": ["python", "scripts/train.py"]},
        # The image has no SageMaker toolkit, so the Script Mode folders are passed explicitly.
        Environment={"SM_CHANNEL_TRAIN": "/opt/ml/input/data/train", "SM_MODEL_DIR": "/opt/ml/model"},
        InputDataConfig=[{"ChannelName": "train", "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": f"s3://{S3_BUCKET}/raw/", "S3DataDistributionType": "FullyReplicated"}}}],
        OutputDataConfig={"S3OutputPath": f"s3://{S3_BUCKET}/sagemaker-output/"},
        ResourceConfig={"InstanceType": instance, "InstanceCount": 1, "VolumeSizeInGB": 10},
        StoppingCondition={"MaxRuntimeInSeconds": 900},
    )


if __name__ == "__main__":
    main()
