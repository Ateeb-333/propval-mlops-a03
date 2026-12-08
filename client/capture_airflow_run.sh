#!/usr/bin/env bash
set -euo pipefail
export AIRFLOW_HOME="$RUNNER_TEMP/airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_ALL_ADMINS=True
export AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=True
export AIRFLOW__DAG_PROCESSOR__REFRESH_INTERVAL=5
export AIRFLOW__SCHEDULER__USE_JOB_SCHEDULE=False
export PROPVAL_ROOT="$PWD" PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export SCIKIT_LEARN_DATA="$RUNNER_TEMP/sklearn-data"
mkdir -p airflow-evidence
python -m include.ml.load_data
python -m include.ml.train
python -m include.ml.evaluate
airflow standalone > airflow-evidence/standalone.txt 2>&1 &
airflow_pid=$!
trap 'if [[ -d "$AIRFLOW_HOME/logs" ]]; then tar -czf airflow-evidence/task-logs.tar.gz -C "$AIRFLOW_HOME" logs; fi; kill "$airflow_pid" 2>/dev/null || true' EXIT
curl --retry 30 --retry-delay 2 --retry-connrefused --fail -sS -o /dev/null http://127.0.0.1:8080/
for _ in {1..45}; do
    if airflow dags list -o plain 2>/dev/null | grep -q retrain_and_promote_pipeline; then
        break
    fi
    sleep 2
done

wait_run() {
    python - "$1" "$2" <<'PY'
import os
from pathlib import Path
import sqlite3
import sys
import time

database = Path(os.environ["AIRFLOW_HOME"]) / "airflow.db"
run, state = sys.argv[1:]
with sqlite3.connect(database) as connection:
    for _ in range(85):
        result = connection.execute("SELECT state FROM dag_run WHERE run_id = ?", (run,)).fetchone()
        if result == (state,):
            print(run, state, flush=True)
            break
        if result and result[0] in {"success", "failed"}:
            raise SystemExit(f"{run} finished in {result[0]}, expected {state}")
        time.sleep(2)
    else:
        raise SystemExit(f"{run} did not reach {state}: {result}")
PY
}

airflow dags trigger retrain_and_promote_pipeline --run-id evidence_train
airflow dags unpause retrain_and_promote_pipeline
wait_run evidence_train success
mv data/incoming_scoring.csv data/incoming_scoring.csv.off
airflow dags trigger batch_scoring_pipeline --run-id evidence_failure
airflow dags unpause batch_scoring_pipeline
wait_run evidence_failure failed
mv data/incoming_scoring.csv.off data/incoming_scoring.csv
airflow dags trigger batch_scoring_pipeline --run-id evidence_recovery
wait_run evidence_recovery success
python client/airflow_browser_evidence.py
