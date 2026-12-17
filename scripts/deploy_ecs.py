"""Deploy the app on ECS Fargate: one container from the ECR image, with a public IP on port 8501.

Usage: python scripts/deploy_ecs.py [--push]   (--push rebuilds and pushes the image first; needs Docker)
Why ECS: App Runner is denied on this account by an organization policy (SCP). Like App Runner, the running task
gets an IAM role to read the bucket and query Athena, so the container holds no AWS keys.
"""
import os
import sys

from deploy_apprunner import ATHENA_DATABASE, AWS_REGION, LLM_MODEL, NAME, S3_BUCKET, app_password, push_image, role, session

ecs, ec2, logs, ecr = (session.client(s) for s in ("ecs", "ec2", "logs", "ecr"))
LOG_GROUP = f"/ecs/{NAME}"


def network() -> tuple[list[str], str]:
    vpc = ec2.describe_vpcs(Filters=[{"Name": "isDefault", "Values": ["true"]}])["Vpcs"][0]["VpcId"]
    subnets = [s["SubnetId"] for s in ec2.describe_subnets(Filters=[{"Name": "vpc-id", "Values": [vpc]}])["Subnets"]]
    found = ec2.describe_security_groups(Filters=[{"Name": "group-name", "Values": [NAME]}, {"Name": "vpc-id", "Values": [vpc]}])["SecurityGroups"]
    if found:
        return subnets, found[0]["GroupId"]
    group = ec2.create_security_group(GroupName=NAME, Description="Patient Data Agent app: port 8501 only", VpcId=vpc)["GroupId"]
    ec2.authorize_security_group_ingress(GroupId=group, IpPermissions=[{"IpProtocol": "tcp", "FromPort": 8501, "ToPort": 8501,
                                                                       "IpRanges": [{"CidrIp": "0.0.0.0/0"}]}])
    return subnets, group


def main():
    image = push_image() if "--push" in sys.argv else ecr.describe_repositories(repositoryNames=[NAME])["repositories"][0]["repositoryUri"] + ":latest"
    bucket = f"arn:aws:s3:::{S3_BUCKET}"
    execution_role = role(f"{NAME}-ecs-execution", "ecs-tasks.amazonaws.com",
                          managed="arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy")
    task_role = role(f"{NAME}-ecs-task", "ecs-tasks.amazonaws.com", inline={
        "Version": "2012-10-17", "Statement": [
            {"Effect": "Allow", "Action": ["s3:ListBucket", "s3:GetBucketLocation"], "Resource": bucket},
            {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"], "Resource": f"{bucket}/*"},
            {"Effect": "Allow", "Action": ["athena:StartQueryExecution", "athena:GetQueryExecution",
                                           "athena:GetQueryResults", "athena:GetWorkGroup"], "Resource": "*"},
            {"Effect": "Allow", "Action": ["glue:GetDatabase", "glue:GetTable", "glue:GetPartitions"], "Resource": "*"}]})
    try:
        logs.create_log_group(logGroupName=LOG_GROUP)
    except logs.exceptions.ResourceAlreadyExistsException:
        pass
    try:  # new accounts may not have the role ECS uses to manage networking yet
        session.client("iam").create_service_linked_role(AWSServiceName="ecs.amazonaws.com")
    except Exception as e:
        if "has been taken" not in str(e):
            raise
    ecs.create_cluster(clusterName=NAME)  # returns the existing cluster if it is already there

    env = {"DATA_SOURCE": "s3", "SQL_BACKEND": "athena", "S3_BUCKET": S3_BUCKET, "AWS_REGION": AWS_REGION,
           "ATHENA_DATABASE": ATHENA_DATABASE, "LLM_PROVIDER": "anthropic", "LLM_MODEL": LLM_MODEL,
           "MAX_QUESTIONS": os.getenv("MAX_QUESTIONS", "30"), "APP_PASSWORD": app_password(),
           "ANTHROPIC_API_KEY": os.environ["ANTHROPIC_API_KEY"]}
    task = ecs.register_task_definition(
        family=NAME, requiresCompatibilities=["FARGATE"], networkMode="awsvpc", cpu="512", memory="2048",
        executionRoleArn=execution_role, taskRoleArn=task_role,
        containerDefinitions=[{"name": NAME, "image": image, "essential": True,
                               "portMappings": [{"containerPort": 8501, "protocol": "tcp"}],
                               "environment": [{"name": k, "value": v} for k, v in env.items()],
                               "logConfiguration": {"logDriver": "awslogs", "options": {
                                   "awslogs-group": LOG_GROUP, "awslogs-region": AWS_REGION, "awslogs-stream-prefix": NAME}}}],
    )["taskDefinition"]["taskDefinitionArn"]

    subnets, group = network()
    services = ecs.describe_services(cluster=NAME, services=[NAME])["services"]
    if services and services[0]["status"] == "ACTIVE":
        ecs.update_service(cluster=NAME, service=NAME, taskDefinition=task, forceNewDeployment=True)
    else:
        ecs.create_service(cluster=NAME, serviceName=NAME, taskDefinition=task, desiredCount=1, launchType="FARGATE",
                           networkConfiguration={"awsvpcConfiguration": {"subnets": subnets, "securityGroups": [group],
                                                                         "assignPublicIp": "ENABLED"}})

    print("Waiting for the task to start...", flush=True)
    ecs.get_waiter("services_stable").wait(cluster=NAME, services=[NAME])
    task_arn = ecs.list_tasks(cluster=NAME, serviceName=NAME, desiredStatus="RUNNING")["taskArns"][0]
    details = ecs.describe_tasks(cluster=NAME, tasks=[task_arn])["tasks"][0]["attachments"][0]["details"]
    eni = next(d["value"] for d in details if d["name"] == "networkInterfaceId")
    ip = ec2.describe_network_interfaces(NetworkInterfaceIds=[eni])["NetworkInterfaces"][0]["Association"]["PublicIp"]
    print(f"URL: http://{ip}:8501   (the app password is APP_PASSWORD in .env; the IP changes if the task restarts)")


if __name__ == "__main__":
    main()
