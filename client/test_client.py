"""Run against a live FastAPI instance and optionally persist the verification matrix."""
import argparse
import json
from pathlib import Path
from time import perf_counter, sleep

import httpx

SAMPLE = dict(MedInc=8.3252, HouseAge=41., AveRooms=6.9841, AveBedrms=1.0238,
              Population=322., AveOccup=2.5556, Latitude=37.88, Longitude=-122.23)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--inference-source", choices=["local", "sagemaker"], default="local")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = [dict(SAMPLE, MedInc=value) for value in (8.3252, 4.2, 2.6)]
    matrix = []
    with httpx.Client(base_url=args.base_url, timeout=75) as client:
        def test(label, method, path, expected, validate, **options):
            started = perf_counter()
            actual = None
            try:
                response = client.request(method, path, **options)
                actual = response.status_code
                body = response.json()
                passed = actual == expected and validate(body)
                detail = "" if passed else str(body)
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                passed, detail, body = False, str(exc), {}
            latency = round((perf_counter() - started) * 1000, 3)
            matrix.append(dict(label=label, method=method, endpoint=path, expected=expected,
                               status=actual, latency_ms=latency, passed=passed))
            print(f"{'PASS' if passed else 'FAIL'} {method:4} {path:15} {actual!s:>3} "
                  f"{latency:8.3f} ms  {label} {detail}")
            return body

        test("ready", "GET", "/health", 200, lambda r: r["model_loaded"] and r["model_version"])
        metadata = test("held-out metrics", "GET", "/model/info", 200,
                        lambda r: all(key in r for key in ("rmse", "mae", "r2", "feature_names")))
        initial = client.get("/stats").json().get("total_predictions_served", 0)
        for i, record in enumerate(records, 1):
            test(f"valid property {i}", "POST", "/predict", 200,
                 lambda r: r["inference_source"] == args.inference_source
                 and r["model_version"] == metadata.get("model_version")
                 and isinstance(r["predicted_median_value"], float) and r["latency_ms"] >= 0,
                 json=record)
        test("zero income", "POST", "/predict", 422, lambda r: bool(r["detail"]),
             json=dict(SAMPLE, MedInc=0))
        test("three properties", "POST", "/predict/batch", 200,
             lambda r: len(r["predictions"]) == r["summary"]["count"] == 3
             and min(r["predictions"]) == r["summary"]["min"],
             json={"records": records})
        for _ in range(20):
            if client.get("/stats").json().get("total_predictions_served", 0) >= initial + 6:
                break
            sleep(0.05)
        test("audit and batch summary", "GET", "/stats", 200,
             lambda r: r["total_predictions_served"] >= initial + 6 and "batch_stats" in r)
        test("live reload", "POST", "/model/reload", 200,
             lambda r: r["previous_model_version"] == metadata.get("model_version")
             and bool(r["new_model_version"]))
    passes = sum(bool(row["passed"]) for row in matrix)
    print(f"{passes}/{len(matrix)} checks passed")
    if args.output:
        args.output.write_text(json.dumps(matrix, indent=2))
    return int(passes != len(matrix))


if __name__ == "__main__":
    raise SystemExit(main())
