import utils.http_session
import utils.transport
import utils.session
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from statistics import mean
from threading import Lock
from time import perf_counter
from uuid import uuid4

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException

from app.schemas import Batch, Property
from include.ml.operations import load_champion, now, read_json
from include.ml.preprocess import FEATURE_COLUMNS

LOG = logging.getLogger(__name__)
MODEL = Path(os.getenv("MODEL_PATH", "artifacts/champion/model.joblib"))
METADATA = Path(os.getenv("METADATA_PATH", "artifacts/champion/metrics.json"))
BATCH_STATS = Path(os.getenv("BATCH_STATS_PATH", "artifacts/batch_stats.json"))
AUDIT = Path(os.getenv("PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl"))
MODE = os.getenv("INFERENCE_MODE", "local")
AUDIT_LOCK = Lock()
RELOAD_LOCK = Lock()


@asynccontextmanager
async def lifespan(api):
    try:
        api.state.champion = load_champion(MODEL, METADATA)
        api.state.session_id = uuid4().hex
        AUDIT.parent.mkdir(parents=True, exist_ok=True)
        AUDIT.touch(exist_ok=True)
        if MODE == "sagemaker":
            import boto3
            from botocore.config import Config
            api.state.endpoint = os.environ["SAGEMAKER_ENDPOINT_NAME"]
            api.state.runtime = boto3.client(
                "sagemaker-runtime", region_name=os.environ["AWS_REGION"],
                config=Config(connect_timeout=5, read_timeout=65, retries={"total_max_attempts": 1}),
            )
        elif MODE != "local":
            raise ValueError(f"Invalid INFERENCE_MODE: {MODE}")
    except Exception:
        LOG.exception("FastAPI startup failed while loading champion or inference configuration")
        raise
    yield


app = FastAPI(title="PropVal Analytics", version="1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True,
            "model_version": app.state.champion[1]["model_version"]}


@app.get("/model/info")
def model_info():
    metadata = app.state.champion[1]
    return dict(metadata, promoted_at=metadata.get("promoted_at"))


@app.post("/model/reload")
def reload_model():
    with RELOAD_LOCK:
        old = app.state.champion[1]["model_version"]
        try:
            replacement = load_champion(MODEL, METADATA)
        except Exception as exc:
            LOG.exception("Champion reload failed")
            raise HTTPException(503, "Champion artifacts could not be loaded") from exc
        app.state.champion = replacement
        return {"previous_model_version": old, "new_model_version": replacement[1]["model_version"]}


def append_audit(entry):
    with AUDIT_LOCK, AUDIT.open("a", encoding="utf-8") as out:
        out.write(json.dumps(entry, allow_nan=False) + "\n")


def infer(records, background, is_batch):
    from math import isfinite

    started = perf_counter()
    model, metadata = app.state.champion
    rows = [record.model_dump() for record in records]
    if MODE == "local":
        predictions = model.predict(pd.DataFrame(rows, columns=FEATURE_COLUMNS)).tolist()
    else:
        try:
            response = app.state.runtime.invoke_endpoint(
                EndpointName=app.state.endpoint, ContentType="application/json",
                Body=json.dumps({"records": rows}).encode(),
            )
            with response["Body"] as body:
                predictions = [float(value) for value in json.load(body)["predictions"]]
            if len(predictions) != len(rows) or not all(map(isfinite, predictions)):
                raise ValueError("Unexpected SageMaker response")
        except Exception as exc:
            LOG.exception("SageMaker invocation failed")
            raise HTTPException(502, "SageMaker inference failed") from exc
    common = {"model_version": metadata["model_version"],
              "latency_ms": round((perf_counter() - started) * 1000, 3),
              "inference_source": MODE}
    audit = dict(common, timestamp=now(), session_id=app.state.session_id)
    if is_batch:
        audit["batch_size"] = len(predictions)
    else:
        audit["predicted_median_value"] = predictions[0]
    background.add_task(append_audit, audit)
    return predictions, common


@app.post("/predict")
def predict(record: Property, background: BackgroundTasks):
    predictions, common = infer([record], background, False)
    return {"predicted_median_value": predictions[0], **common}


@app.post("/predict/batch")
def predict_batch(batch: Batch, background: BackgroundTasks):
    predictions, common = infer(batch.records, background, True)
    return {"predictions": predictions,
            "summary": {"count": len(predictions), "mean": mean(predictions),
                        "min": min(predictions), "max": max(predictions)}, **common}


@app.get("/stats")
def stats():
    latencies = []
    count = 0
    with AUDIT_LOCK, AUDIT.open(encoding="utf-8") as lines:
        for line in lines:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                LOG.warning("Skipping malformed audit line")
                continue
            if event.get("session_id") == app.state.session_id:
                count += event.get("batch_size", 1)
                latencies.append(event["latency_ms"])
    try:
        batch = read_json(BATCH_STATS)
    except FileNotFoundError:
        batch = None
    return {"total_predictions_served": count,
            "mean_response_latency_ms": round(mean(latencies), 3) if latencies else 0,
            "batch_stats": batch}
