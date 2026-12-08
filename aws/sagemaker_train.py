"""SageMaker script-mode training and JSON inference handlers."""
import argparse
import json
import math
import os
import shutil
from pathlib import Path

import joblib
import pandas as pd

from include.ml.preprocess import FEATURE_COLUMNS
from include.ml.train import train_model


def model_fn(model_dir):
    return joblib.load(Path(model_dir) / "model.joblib")


def input_fn(body, content_type):
    if content_type.split(";")[0].strip() != "application/json":
        raise ValueError("Expected application/json")
    payload = json.loads(body)
    records = payload.get("records", [payload]) if isinstance(payload, dict) else None
    if not isinstance(records, list) or not 1 <= len(records) <= 50:
        raise ValueError("Expected between 1 and 50 records")
    for record in records:
        if not isinstance(record, dict) or set(record) != set(FEATURE_COLUMNS):
            raise ValueError("Expected exactly the eight California Housing features")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in record.values()):
            raise ValueError("All features must be finite numbers")
    return pd.DataFrame(records, columns=FEATURE_COLUMNS)


def predict_fn(frame, model):
    return {"predictions": model.predict(frame).tolist()}


def output_fn(prediction, accept):
    if accept not in ("application/json", "*/*"):
        raise ValueError("Expected application/json response format")
    return json.dumps(prediction), "application/json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", choices=["random_forest", "hist_gb"], required=True)
    parser.add_argument("--train-dir", type=Path, default=os.environ.get("SM_CHANNEL_TRAIN"), required="SM_CHANNEL_TRAIN" not in os.environ)
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("SM_MODEL_DIR"), required="SM_MODEL_DIR" not in os.environ)
    args = parser.parse_args()
    source = args.train_dir / "combined.csv"
    train_model(source, args.model_dir / "model.joblib", args.model_name)
    code = args.model_dir / "code"
    code.mkdir(exist_ok=True)
    shutil.copy2(__file__, code / "sagemaker_train.py")
    shutil.copytree(Path(__file__).parent / "include" if (Path(__file__).parent / "include").is_dir()
                    else Path(__file__).resolve().parents[1] / "include", code / "include",
                    dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))


if __name__ == "__main__":
    main()
