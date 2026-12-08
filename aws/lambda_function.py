"""Python 3.12 Lambda Function URL entry point."""
import base64
import json
import math
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

FEATURES = ("MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population",
            "AveOccup", "Latitude", "Longitude")


def reply(status, body):
    return {"statusCode": status, "headers": {"content-type": "application/json"},
            "body": json.dumps(body)}


def handler(event, context):
    started = time.perf_counter()
    method = event.get("requestContext", {}).get("http", {}).get("method", "POST")
    if method != "POST":
        return reply(405, {"error": "Use POST"})
    try:
        body = event.get("body") or ""
        if event.get("isBase64Encoded"):
            body = base64.b64decode(body, validate=True)
        record = json.loads(body)
        if not isinstance(record, dict):
            raise ValueError("Expected a JSON object")
        missing = [key for key in FEATURES if key not in record]
        if missing:
            raise ValueError("Missing fields: " + ", ".join(missing))
        if set(record) != set(FEATURES):
            raise ValueError("Unknown feature fields")
        if any(type(value) not in (float, int) or not math.isfinite(value) for value in record.values()):
            raise ValueError("Expected finite numeric feature values")
    except (ValueError, TypeError, OverflowError) as exc:
        print(json.dumps({"status": 400, "latency_ms": round((time.perf_counter()-started)*1000, 3)}))
        return reply(400, {"error": str(exc)})

    target = os.getenv("EC2_API_URL")
    if not target:
        return reply(500, {"error": "EC2_API_URL is missing"})
    request = Request(target.rstrip("/") + "/predict", json.dumps(record).encode(),
                      {"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=24) as upstream:
            status, data = upstream.status, json.load(upstream)
    except HTTPError as exc:
        status = exc.code
        try:
            data = json.load(exc)
        except ValueError:
            data = {"error": "EC2 returned an HTTP error"}
        finally:
            exc.close()
    except (URLError, TimeoutError, ValueError):
        status, data = 502, {"error": "EC2 inference unavailable"}

    elapsed = round((time.perf_counter() - started) * 1000, 3)
    print(json.dumps({"upstream_status": status, "latency_ms": elapsed}))
    return reply(status, {**data, "proxy_latency_ms": elapsed})
