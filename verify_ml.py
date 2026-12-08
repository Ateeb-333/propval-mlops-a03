"""Exercise the same ML operations locally without an Airflow scheduler."""
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from include.ml import operations as ml

logging.basicConfig(level=logging.INFO)
started = time.perf_counter()
training = ml.ingest("local-verification")
with ThreadPoolExecutor(2) as pool:
    forest, boosting = pool.map(lambda name: ml.candidate(training, name), ml.FAMILIES)
results = [forest, boosting]
current = ml.read_json(ml.METADATA)
_, approved, reason = ml.promotion_decision(results, current)
version = ml.promote(results) if approved else current["model_version"]
_, approved_again, repeat_reason = ml.promotion_decision(results, ml.read_json(ml.METADATA))
assert not approved_again
ml.check_scoring()
scored = ml.score("local-verification")
ml.save_predictions(scored, "local-verification")
summary = ml.monitor(scored)
print(json.dumps({
    "baseline": current, "candidates": results, "comparison": reason,
    "active_version": version, "repeat_comparison": repeat_reason,
    "batch": summary, "elapsed_seconds": round(time.perf_counter()-started, 3),
}, indent=2))
