"""Exercise Lambda parsing and forwarding against a supplied local FastAPI endpoint."""
import argparse
import json
import os

from aws.lambda_function import handler
from client.test_client import SAMPLE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    os.environ["EC2_API_URL"] = args.base_url
    invalid = {key: value for key, value in SAMPLE.items() if key != "MedInc"}
    for name, record, expected in (("valid", SAMPLE, 200), ("missing field", invalid, 400)):
        response = handler({"body": json.dumps(record)}, None)
        print(name, response["statusCode"], response["body"])
        assert response["statusCode"] == expected


if __name__ == "__main__":
    main()
