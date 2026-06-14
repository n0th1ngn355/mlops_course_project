from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from clearml import Dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload sentiment CSV as ClearML Dataset.")
    parser.add_argument("--dataset-name", default="Sentiment Text Dataset")
    parser.add_argument("--dataset-project", default="Text Classification MLOps")
    parser.add_argument("--dataset-version", default="1.0.0")
    parser.add_argument("--data-path", default="data/sentiment_sample.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data_path).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {data_path}")

    frame = pd.read_csv(data_path)
    required_columns = {"text", "label"}
    missing = required_columns.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset must contain columns {sorted(required_columns)}; missing {sorted(missing)}")

    dataset = Dataset.create(
        dataset_name=args.dataset_name,
        dataset_project=args.dataset_project,
        dataset_version=args.dataset_version,
        description="Small text sentiment dataset for the ClearML MLOps lifecycle project.",
    )
    dataset.add_files(path=str(data_path))

    logger = dataset.get_logger()
    logger.report_table(
        title="Dataset preview",
        series="head",
        table_plot=frame.head(10),
    )
    logger.report_histogram(
        title="Label distribution",
        series="labels",
        values=frame["label"].value_counts().sort_index().to_list(),
        xlabels=frame["label"].value_counts().sort_index().index.to_list(),
        yaxis="samples",
    )

    dataset.upload()
    dataset.finalize()

    print(f"Dataset id: {dataset.id}")
    print(f"Dataset name: {args.dataset_name}")
    print(f"Dataset project: {args.dataset_project}")
    print(f"Dataset version: {args.dataset_version}")


if __name__ == "__main__":
    main()

