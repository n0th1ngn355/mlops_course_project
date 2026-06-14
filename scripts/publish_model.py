from __future__ import annotations

import argparse

from clearml import Model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish a trained ClearML model to Model Registry.")
    parser.add_argument("--model-id", required=True, help="Output model ID printed by src.train.")
    parser.add_argument("--tag", action="append", default=["registry", "sentiment"], help="Tag to add; can be repeated.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = Model(model_id=args.model_id)
    if args.tag:
        if hasattr(model, "set_tags"):
            model.set_tags(args.tag)
        elif hasattr(model, "add_tags"):
            model.add_tags(args.tag)
    model.publish()
    print(f"Published model to ClearML Model Registry: {args.model_id}")
    print(f"Tags: {', '.join(args.tag)}")


if __name__ == "__main__":
    main()
