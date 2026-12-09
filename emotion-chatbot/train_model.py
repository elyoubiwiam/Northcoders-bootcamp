"""Train an emotion classifier and save it with pickle."""

import argparse
import logging
import os
import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocess import normalise

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

DEFAULT_DATA_PATH = os.environ.get(
    "CLEANED_DATA_PATH",
    os.path.join(os.environ.get("DATA_DIR", "data"), "cleaned_dataset.csv"),
)
DEFAULT_MODEL_PATH = os.environ.get("MODEL_PATH", "models/trained_model.pkl")


def load_data(path):
    """Load the cleaned data from a local path or a URL such as s3://."""
    logger.info("Loading data from %s", path)
    return pd.read_csv(path)


def split_data(df):
    """Split the data using the dataset's own train, validation and test sets."""
    return tuple(df[df["split"] == name] for name in ("train", "validation", "test"))


def get_candidates():
    """Return the models to compare."""
    return {
        "naive_bayes": MultinomialNB(),
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced"
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }


def build_pipeline(model):
    """Join the text vectoriser and the model, so it accepts raw text."""
    vectoriser = TfidfVectorizer(preprocessor=normalise, ngram_range=(1, 2))
    return Pipeline([("tfidf", vectoriser), ("model", model)])


def evaluate(pipeline, df):
    """Return accuracy, precision, recall and F1, averaged equally by label."""
    predictions = pipeline.predict(df["text"])
    precision, recall, f1, _ = precision_recall_fscore_support(
        df["label_name"], predictions, average="macro", zero_division=0
    )
    return {
        "accuracy": accuracy_score(df["label_name"], predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def log_metrics(title, metrics):
    values = ", ".join(f"{name}={value:.3f}" for name, value in metrics.items())
    logger.info("%s: %s", title, values)


def log_report(pipeline, df):
    """Log the classification report and confusion matrix."""
    predictions = pipeline.predict(df["text"])
    labels = list(pipeline.classes_)
    report = classification_report(df["label_name"], predictions, zero_division=0)
    matrix = pd.DataFrame(
        confusion_matrix(df["label_name"], predictions, labels=labels),
        index=labels,
        columns=labels,
    )
    logger.info("Classification report:\n%s", report)
    logger.info("Confusion matrix (rows = actual, columns = predicted):\n%s", matrix)


def train_best_model(train, validation):
    """Train each candidate and keep the one with the best validation F1."""
    best_name, best_pipeline, best_f1 = None, None, -1.0
    for name, model in get_candidates().items():
        pipeline = build_pipeline(model).fit(train["text"], train["label_name"])
        metrics = evaluate(pipeline, validation)
        log_metrics(f"{name} (validation)", metrics)
        if metrics["f1"] > best_f1:
            best_name, best_pipeline, best_f1 = name, pipeline, metrics["f1"]
    logger.info("Best model: %s", best_name)
    return best_pipeline


def save_model(pipeline, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(pipeline, f)
    logger.info("Saved model to %s", path)


def main(data_path=DEFAULT_DATA_PATH, model_path=DEFAULT_MODEL_PATH):
    train, validation, test = split_data(load_data(data_path))
    pipeline = train_best_model(train, validation)
    log_metrics("Final result (test)", evaluate(pipeline, test))
    log_report(pipeline, test)
    save_model(pipeline, model_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    main(args.data, args.model)