from __future__ import annotations

import argparse
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Submit two ClearML Agent experiments.")
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--queue", default="students")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiments = [
        {
            "task_name": "sentiment-tfidf-logreg-unigram",
            "model_type": "logreg",
            "max_features": "1000",
            "ngram_max": "1",
            "logreg_c": "1.0",
        },
        {
            "task_name": "sentiment-tfidf-logreg-bigram",
            "model_type": "logreg",
            "max_features": "3000",
            "ngram_max": "2",
            "logreg_c": "0.7",
        },
    ]

    for experiment in experiments:
        command = [
            sys.executable,
            "-m",
            "src.train",
            "--remote",
            "--dataset-id",
            args.dataset_id,
            "--queue",
            args.queue,
            "--task-name",
            experiment["task_name"],
            "--model-type",
            experiment["model_type"],
            "--max-features",
            experiment["max_features"],
            "--ngram-max",
            experiment["ngram_max"],
            "--logreg-c",
            experiment["logreg_c"],
        ]
        print("Submitting:", " ".join(command))
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

