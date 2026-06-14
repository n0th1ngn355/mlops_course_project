from __future__ import annotations

import argparse
import os
import time

import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Call the ClearML Serving endpoint over HTTP.")
    parser.add_argument(
        "--endpoint-url",
        default=os.getenv("SENTIMENT_ENDPOINT_URL", "http://localhost:8082/serve/sentiment-classifier/1"),
    )
    parser.add_argument("--text", default="The app is fast and easy to use.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    response = requests.post(args.endpoint_url, json={"text": args.text}, timeout=10)
    latency_ms = (time.perf_counter() - start) * 1000
    response.raise_for_status()
    print(response.json())
    print(f"latency_ms={latency_ms:.1f}")


if __name__ == "__main__":
    main()
