from __future__ import annotations

import argparse

from clearml import Task


def response_payload(response) -> dict:
    for attr in ("response", "data"):
        payload = getattr(response, attr, None)
        if isinstance(payload, dict):
            return payload
    if hasattr(response, "json"):
        payload = response.json()
        if isinstance(payload, dict):
            return payload
    if isinstance(response, dict):
        return response
    raise TypeError(f"Unsupported ClearML response type: {type(response)!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a ClearML task queue if it does not exist.")
    parser.add_argument("--queue", default="students")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    session = Task._get_default_session()
    response = session.send_request("queues", "get_all", json={})
    queues = response_payload(response).get("queues", [])
    existing = next((queue for queue in queues if queue.get("name") == args.queue or queue.get("id") == args.queue), None)
    if existing:
        print(f"Queue already exists: name={existing.get('name')} id={existing.get('id')}")
        return

    response = session.send_request("queues", "create", json={"name": args.queue})
    queue_id = response_payload(response).get("id")
    print(f"Created queue: name={args.queue} id={queue_id}")


if __name__ == "__main__":
    main()
