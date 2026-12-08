#!/usr/bin/env bash
# Delete only the assignment resources explicitly identified in the environment.
set -euo pipefail
: "${AWS_REGION:?}" "${SAGEMAKER_ENDPOINT_NAME:?}" "${LAMBDA_NAME:?}" "${EC2_INSTANCE_ID:?}"
export AWS_DEFAULT_REGION="$AWS_REGION"
record_error=0
run() { "$@" || record_error=1; }
run aws lambda delete-function-url-config --function-name "$LAMBDA_NAME"
run aws lambda delete-function --function-name "$LAMBDA_NAME"
run aws sagemaker delete-endpoint --endpoint-name "$SAGEMAKER_ENDPOINT_NAME"
for ((i=0; i<60; i++)); do
    if output=$(aws sagemaker describe-endpoint --endpoint-name "$SAGEMAKER_ENDPOINT_NAME" 2>&1); then
        sleep 5
    elif [[ "$output" == *"Could not find endpoint"* || "$output" == *"does not exist"* ]]; then
        printf '%s\n' "$output"
        break
    else
        printf '%s\n' "$output" >&2
        record_error=1
        break
    fi
done
run aws sagemaker delete-endpoint-config --endpoint-config-name "$SAGEMAKER_ENDPOINT_NAME"
run aws sagemaker delete-model --model-name "$SAGEMAKER_ENDPOINT_NAME"
run aws ec2 terminate-instances --instance-ids "$EC2_INSTANCE_ID"
run aws ec2 wait instance-terminated --instance-ids "$EC2_INSTANCE_ID"
run aws ec2 describe-instances --instance-ids "$EC2_INSTANCE_ID" --query 'Reservations[].Instances[].[InstanceId,State.Name]' --output table
exit "$record_error"
