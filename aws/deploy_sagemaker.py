"""Deploy the winning pipeline after checking account-specific Free Tier eligibility."""
import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import boto3
import pandas as pd
import sagemaker
from sagemaker.serverless import ServerlessInferenceConfig
from sagemaker.sklearn.estimator import SKLearn

from client.test_client import SAMPLE
from include.ml.operations import FAMILIES
from include.ml.preprocess import validate_dataframe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True)
    parser.add_argument("--role-arn", required=True)
    parser.add_argument("--name", required=True, help="Unique short resource prefix")
    parser.add_argument("--free-tier-confirmed", action="store_true")
    args = parser.parse_args()
    if not args.free_tier_confirmed:
        parser.error("Verify remaining SageMaker training, serverless, S3 and logging coverage first")
    aws = boto3.Session(region_name=args.region)
    session = sagemaker.Session(boto_session=aws)
    metadata = json.loads(Path("artifacts/champion/metrics.json").read_text())
    names = {family: name for name, family in FAMILIES.items()}
    model_name = names[metadata["model_family"]]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source"
        source.mkdir()
        shutil.copy2("aws/sagemaker_train.py", source)
        shutil.copytree("include", source / "include", ignore=shutil.ignore_patterns("__pycache__"))
        frames = [pd.read_csv(f"data/{name}.csv") for name in ("baseline_train", "new_batch")]
        for frame in frames:
            validate_dataframe(frame)
        training = root / "combined.csv"
        pd.concat(frames, ignore_index=True).to_csv(training, index=False)
        training_uri = session.upload_data(str(training), key_prefix=f"{args.name}/train")
        estimator = SKLearn(
            entry_point="sagemaker_train.py", source_dir=str(source), role=args.role_arn,
            framework_version="1.9-0", py_version="py312", instance_count=1,
            instance_type="ml.m5.xlarge", sagemaker_session=session, base_job_name=args.name,
            output_path=f"s3://{session.default_bucket()}/{args.name}/output",
            code_location=f"s3://{session.default_bucket()}/{args.name}/code",
            hyperparameters={"model-name": model_name}, max_run=600,
            disable_profiler=True, debugger_hook_config=False,
        )
        estimator.fit({"train": training_uri}, job_name=f"{args.name}-train")
        print("Managed training artifact:", estimator.model_data)
        estimator.deploy(
            endpoint_name=args.name, model_name=args.name,
            serverless_inference_config=ServerlessInferenceConfig(memory_size_in_mb=2048, max_concurrency=2),
        )
    runtime = aws.client("sagemaker-runtime")
    for label in ("first observed", "warm"):
        started = time.perf_counter()
        response = runtime.invoke_endpoint(EndpointName=args.name, ContentType="application/json",
                                           Accept="application/json", Body=json.dumps(SAMPLE))
        print(json.dumps({"sample": label, "latency_ms": round((time.perf_counter()-started)*1000, 3),
                          "response": json.load(response["Body"])}))


if __name__ == "__main__":
    main()
