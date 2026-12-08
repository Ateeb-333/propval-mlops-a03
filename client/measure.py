"""Capture first-observed and warm request times for one deployment path."""
import argparse
import json
from time import perf_counter

import httpx

from client.test_client import SAMPLE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predict_url")
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    with httpx.Client(timeout=80) as client:
        for index in range(args.samples):
            started = perf_counter()
            response = client.post(args.predict_url, json=SAMPLE)
            elapsed = (perf_counter() - started) * 1000
            response.raise_for_status()
            print(json.dumps({"sample": "first observed" if index == 0 else f"warm {index}",
                              "http_status": response.status_code, "latency_ms": round(elapsed, 3),
                              **{"result": response.json()}}))


if __name__ == "__main__":
    main()
