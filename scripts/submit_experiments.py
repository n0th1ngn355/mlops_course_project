from __future__ import annotations

import argparse
from pathlib import Path

from clearml import Task


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Submit two ClearML Agent experiments.")
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--queue", default="students")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    train_script = repo_root / "src" / "train.py"
    experiments = [
        {
            "task_name": "sentiment-word-logreg-unigram",
            "model_type": "logreg",
            "analyzer": "word",
            "max_features": "500",
            "ngram_min": "1",
            "ngram_max": "1",
            "logreg_c": "0.3",
            "eval_steps": "8",
        },
        {
            "task_name": "sentiment-char-nb-ngrams",
            "model_type": "nb",
            "analyzer": "char_wb",
            "max_features": "1500",
            "ngram_min": "3",
            "ngram_max": "5",
            "logreg_c": "1.0",
            "eval_steps": "8",
        },
    ]

    for experiment in experiments:
        argparse_args = [
            ("dataset_id", args.dataset_id),
            ("queue", args.queue),
            ("task_name", experiment["task_name"]),
            ("model_type", experiment["model_type"]),
            ("analyzer", experiment["analyzer"]),
            ("max_features", experiment["max_features"]),
            ("ngram_min", experiment["ngram_min"]),
            ("ngram_max", experiment["ngram_max"]),
            ("logreg_c", experiment["logreg_c"]),
            ("eval_steps", experiment["eval_steps"]),
        ]
        task = Task.create(
            project_name="Text Classification MLOps",
            task_name=experiment["task_name"],
            repo=None,
            script=str(train_script),
            working_directory=str(train_script.parent),
            packages=[
                "clearml==1.16.5",
                "joblib==1.4.2",
                "matplotlib==3.9.2",
                "numpy==1.26.4",
                "pandas==2.2.3",
                "scikit-learn==1.2.2",
            ],
            argparse_args=argparse_args,
            add_task_init_call=False,
            force_single_script_file=True,
        )
        Task.enqueue(task, queue_name=args.queue)
        print(
            "Submitted task:",
            experiment["task_name"],
            "task_id=",
            task.id,
            "dataset_id=",
            args.dataset_id,
        )


if __name__ == "__main__":
    main()
