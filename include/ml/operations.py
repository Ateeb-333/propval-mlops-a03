"""Shared filesystem operations used by the Airflow tasks and local rehearsal."""
import fcntl
import json
import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from include.ml.evaluate import evaluate_model
from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe
from include.ml.train import train_model

ROOT = Path(os.environ.get("PROPVAL_ROOT", Path(__file__).resolve().parents[2]))
DATA, ARTIFACTS = ROOT / "data", ROOT / "artifacts"
CHAMPION = ARTIFACTS / "champion"
MODEL, METADATA = CHAMPION / "model.joblib", CHAMPION / "metrics.json"
FAMILIES = {"random_forest": "RandomForestRegressor", "hist_gb": "HistGradientBoostingRegressor"}
LOG = logging.getLogger(__name__)


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump(value, out, indent=2, allow_nan=False)
            out.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def champion_lock(directory, exclusive=False):
    with (Path(directory) / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield


def load_champion(model=MODEL, metadata=METADATA):
    with champion_lock(Path(metadata).parent):
        info = read_json(metadata)
        pipeline = joblib.load(model)
    if info["feature_names"] != FEATURE_COLUMNS or list(pipeline.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError("Champion feature schema mismatch")
    return pipeline, info


def workspace(run_id):
    return ARTIFACTS / "runs" / run_id.replace("/", "_").replace(":", "_")


def ingest(run_id):
    frames = [pd.read_csv(DATA / name) for name in ("baseline_train.csv", "new_batch.csv")]
    for frame in frames:
        validate_dataframe(frame)
    combined = pd.concat(frames, ignore_index=True)
    output = workspace(run_id) / "combined.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, index=False)
    LOG.info("Validated %d training rows", len(combined))
    return str(output)


def candidate(training, name):
    output = Path(training).parent / f"{name}.joblib"
    train_model(training, output, name)
    metrics = evaluate_model(output, DATA / "eval_holdout.csv", model_family=FAMILIES[name])
    return {"path": str(output), "metrics": metrics}


def promotion_decision(candidates, current):
    winner = max(candidates, key=lambda result: result["metrics"]["r2"])
    r2 = winner["metrics"]["r2"]
    delta = round(r2 - current["r2"], 10)
    reason = f"Best {winner['metrics']['model_family']} R2={r2:.4f}, champion R2={current['r2']:.4f}, delta={delta:.4f}"
    return winner, r2 >= 0.78 and delta >= 0.005, reason


def promote(candidates):
    with champion_lock(CHAMPION, exclusive=True):
        current = read_json(METADATA)
        winner, approved, reason = promotion_decision(candidates, current)
        if not approved:
            LOG.info("Promotion no longer qualifies: %s", reason)
            return current["model_version"]
        old = current["model_version"]
        version = f"{int(old.split('.')[0]) + 1}.0.0"
        archive = ARTIFACTS / "archive" / f"v{old}"
        archive.mkdir(parents=True, exist_ok=True)
        shutil.copy2(MODEL, archive / MODEL.name)
        shutil.copy2(METADATA, archive / METADATA.name)
        info = dict(winner["metrics"], model_version=version, promoted_at=now())
        with tempfile.TemporaryDirectory(dir=CHAMPION) as stage:
            staged_model = Path(stage) / MODEL.name
            shutil.copy2(winner["path"], staged_model)
            staged_model.replace(MODEL)
            try:
                write_json(METADATA, info)
            except OSError:
                shutil.copy2(archive / MODEL.name, staged_model)
                staged_model.replace(MODEL)
                raise
        LOG.info("Promoted %s to %s. %s", old, version, reason)
        return version


def check_scoring():
    frame = pd.read_csv(DATA / "incoming_scoring.csv")
    validate_scoring(frame)
    _, metadata = load_champion()
    LOG.info("Ready to score %d rows using v%s", len(frame), metadata["model_version"])


def validate_scoring(frame):
    validate_dataframe(frame, require_target=False)
    if set(frame.columns) != set(FEATURE_COLUMNS):
        raise ValueError("Scoring data must contain exactly the eight feature columns")


def score(run_id):
    frame = pd.read_csv(DATA / "incoming_scoring.csv")
    validate_scoring(frame)
    model, metadata = load_champion()
    frame["prediction"] = model.predict(frame[FEATURE_COLUMNS])
    output = workspace(run_id) / "scored.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return {"path": str(output), "model_version": metadata["model_version"], "generated_at": now()}


def save_predictions(result, run_id):
    folder = ARTIFACTS / "predictions"
    folder.mkdir(exist_ok=True)
    target = folder / f"batch_{workspace(run_id).name}.csv"
    shutil.copy2(result["path"], target)
    return str(target)


def monitor(result):
    values = pd.read_csv(result["path"])["prediction"]
    summary = {
        "record_count": len(values),
        "mean_prediction": float(values.mean()),
        "min_prediction": float(values.min()),
        "max_prediction": float(values.max()),
        "extreme_prediction_count": int(((values < 0.5) | (values > 5.0)).sum()),
        "model_version": result["model_version"],
        "generated_at": result["generated_at"],
    }
    write_json(ARTIFACTS / "batch_stats.json", summary)
    LOG.info("Batch summary: %s", summary)
    return summary
