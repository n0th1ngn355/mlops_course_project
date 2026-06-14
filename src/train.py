from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from clearml import Dataset, Logger, OutputModel, Task
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a ClearML-tracked sentiment classifier.")
    parser.add_argument("--project-name", default="Text Classification MLOps")
    parser.add_argument("--task-name", default="sentiment-tfidf")
    parser.add_argument("--dataset-id", required=True, help="ClearML Dataset ID created by scripts/create_dataset.py.")
    parser.add_argument("--data-file", default="sentiment_sample.csv")
    parser.add_argument("--queue", default="students")
    parser.add_argument("--remote", action="store_true", help="Enqueue this task and let ClearML Agent execute it.")
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-features", type=int, default=2000)
    parser.add_argument("--analyzer", choices=["word", "char_wb"], default="word")
    parser.add_argument("--ngram-min", type=int, default=1)
    parser.add_argument("--ngram-max", type=int, default=1)
    parser.add_argument("--eval-steps", type=int, default=8)
    parser.add_argument("--model-type", choices=["logreg", "nb"], default="logreg")
    parser.add_argument("--logreg-c", type=float, default=1.0)
    parser.add_argument("--model-name", default="Sentiment TF-IDF Classifier")
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


def current_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def build_pipeline(args: argparse.Namespace) -> Pipeline:
    if args.model_type == "logreg":
        classifier = LogisticRegression(
            C=args.logreg_c,
            max_iter=1000,
            random_state=args.random_state,
        )
    else:
        classifier = MultinomialNB()

    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    max_features=args.max_features,
                    analyzer=args.analyzer,
                    ngram_range=(args.ngram_min, args.ngram_max),
                ),
            ),
            ("classifier", classifier),
        ]
    )


def load_dataset(dataset_id: str, data_file: str) -> pd.DataFrame:
    dataset = Dataset.get(dataset_id=dataset_id)
    dataset_path = Path(dataset.get_local_copy())
    csv_path = dataset_path / data_file
    if not csv_path.exists():
        candidates = sorted(dataset_path.glob("*.csv"))
        if len(candidates) == 1:
            csv_path = candidates[0]
        else:
            raise FileNotFoundError(f"Cannot find {data_file} in ClearML dataset local copy: {dataset_path}")

    frame = pd.read_csv(csv_path)
    frame = frame.dropna(subset=["text", "label"]).copy()
    frame["text"] = frame["text"].astype(str)
    frame["label"] = frame["label"].astype(str)
    return frame


def stratified_prefix(
    train_x: pd.Series,
    train_y: pd.Series,
    fraction: float,
    random_state: int,
) -> tuple[pd.Series, pd.Series]:
    frame = pd.DataFrame({"text": train_x, "label": train_y}).reset_index(drop=True)
    parts = []
    for _, group in frame.groupby("label", sort=True):
        sample_size = max(1, int(round(len(group) * fraction)))
        sample_size = min(sample_size, len(group))
        parts.append(group.sample(n=sample_size, random_state=random_state))

    subset = pd.concat(parts).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return subset["text"], subset["label"]


def main() -> None:
    task = Task.init(
        project_name="Text Classification MLOps",
        task_name="sentiment-tfidf",
        output_uri=os.getenv("CLEARML_FILES_HOST", True),
    )
    args = parse_args()

    task.add_requirements("numpy", "1.26.4")
    task.add_requirements("scikit-learn", "1.2.2")
    task.add_requirements("pandas", "2.2.3")
    task.add_tags(["sentiment", "tfidf", "course-project"])

    config = vars(args).copy()
    config["git_commit"] = current_git_commit()
    task.connect(config)

    if args.remote:
        task.execute_remotely(queue_name=args.queue, clone=False, exit_process=True)

    logger: Logger = task.get_logger()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_dataset(args.dataset_id, args.data_file)
    logger.report_table("Dataset", "preview", table_plot=frame.head(10), iteration=0)

    train_x, test_x, train_y, test_y = train_test_split(
        frame["text"],
        frame["label"],
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=frame["label"],
    )

    pipeline = build_pipeline(args)
    eval_steps = max(2, args.eval_steps)
    learning_curve_rows = []
    for iteration in range(1, eval_steps + 1):
        fraction = iteration / eval_steps
        subset_x, subset_y = stratified_prefix(
            train_x,
            train_y,
            fraction=fraction,
            random_state=args.random_state + iteration,
        )
        step_pipeline = clone(pipeline)
        step_pipeline.fit(subset_x, subset_y)
        step_pred_y = step_pipeline.predict(test_x)
        step_accuracy = accuracy_score(test_y, step_pred_y)
        step_f1 = f1_score(test_y, step_pred_y, average="macro")
        logger.report_scalar("learning_curve", "accuracy", step_accuracy, iteration=iteration)
        logger.report_scalar("learning_curve", "f1_macro", step_f1, iteration=iteration)
        logger.report_scalar("learning_curve", "train_samples", len(subset_x), iteration=iteration)
        learning_curve_rows.append(
            {
                "iteration": iteration,
                "train_fraction": fraction,
                "train_samples": len(subset_x),
                "accuracy": step_accuracy,
                "f1_macro": step_f1,
            }
        )

    pipeline.fit(train_x, train_y)

    pred_y = pipeline.predict(test_x)
    accuracy = accuracy_score(test_y, pred_y)
    f1 = f1_score(test_y, pred_y, average="macro")
    logger.report_scalar("final_metrics", "accuracy", accuracy, iteration=eval_steps)
    logger.report_scalar("final_metrics", "f1_macro", f1, iteration=eval_steps)

    labels = sorted(frame["label"].unique())
    cm = confusion_matrix(test_y, pred_y, labels=labels)
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    display.plot(cmap="Blues", values_format="d")
    plt.title("Confusion matrix")
    fig = plt.gcf()
    logger.report_matplotlib_figure(
        title="Confusion matrix",
        series="test",
        figure=fig,
        iteration=0,
        report_image=True,
    )
    plt.close(fig)
    logger.report_confusion_matrix(
        title="Confusion matrix data",
        series="test",
        matrix=cm,
        xaxis="Predicted label",
        yaxis="True label",
        xlabels=labels,
        ylabels=labels,
        iteration=0,
    )

    metrics_path = output_dir / "metrics.csv"
    pd.DataFrame(learning_curve_rows + [{"iteration": "final", "accuracy": accuracy, "f1_macro": f1}]).to_csv(
        metrics_path,
        index=False,
    )
    task.upload_artifact("metrics", artifact_object=str(metrics_path))

    model_path = output_dir / "model.joblib"
    joblib.dump(pipeline, model_path, compress=True)
    task.upload_artifact("model_joblib_artifact", artifact_object=str(model_path))

    output_model = OutputModel(
        task=task,
        name=args.model_name,
        framework="scikit-learn",
    )
    output_model.update_weights(
        weights_filename=str(model_path),
        upload_uri=os.getenv("CLEARML_FILES_HOST"),
    )

    print(f"accuracy={accuracy:.4f}")
    print(f"f1_macro={f1:.4f}")
    print(f"model_path={model_path}")
    print(f"clearml_task_id={task.id}")
    print(f"clearml_output_model_id={output_model.id}")

    task.mark_completed()


if __name__ == "__main__":
    main()
