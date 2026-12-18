#!/usr/bin/env bash
set -euo pipefail
# Tag and push the image to AWS ECR (creates the repo if it is missing).
#
# Required env:
#   AWS_REGION     e.g. us-east-1
#   ECR_ACCOUNT    your 12-digit AWS account id
# Optional env:
#   ECR_REPO       ECR repository name   (default: landcover-seg)
#   IMAGE          local image name      (default: landcover-seg)
#   TAG            image tag             (default: cpu)
#   AWS_PROFILE    named AWS profile to use (also honored by the AWS CLI itself)
#
# Example:
#   AWS_REGION=us-east-1 ECR_ACCOUNT=123456789012 AWS_PROFILE=myprofile TAG=cu124 docker/push_ecr.sh

AWS_REGION="${AWS_REGION:?set AWS_REGION}"
ECR_ACCOUNT="${ECR_ACCOUNT:?set ECR_ACCOUNT (12-digit AWS account id)}"
ECR_REPO="${ECR_REPO:-landcover-seg}"
IMAGE="${IMAGE:-landcover-seg}"
TAG="${TAG:-cpu}"

# Pass --profile to aws when AWS_PROFILE is set.
awsx() { aws ${AWS_PROFILE:+--profile "$AWS_PROFILE"} "$@"; }

REGISTRY="${ECR_ACCOUNT}.dkr.ecr.${AWS_REGION}.amazonaws.com"
REMOTE="${REGISTRY}/${ECR_REPO}:${TAG}"

# Ensure the repository exists.
awsx ecr describe-repositories --repository-names "$ECR_REPO" --region "$AWS_REGION" >/dev/null 2>&1 \
  || awsx ecr create-repository --repository-name "$ECR_REPO" --region "$AWS_REGION" >/dev/null

# Log docker in to ECR.
awsx ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "$REGISTRY"

docker tag "${IMAGE}:${TAG}" "$REMOTE"
docker push "$REMOTE"
echo "pushed $REMOTE"
