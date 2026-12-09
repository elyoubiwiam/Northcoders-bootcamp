"""Download the emotion dataset, clean it and save it as CSV."""

import logging
import os
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

DATASET_NAME = "dair-ai/emotion"
DATASET_CONFIG = "split"
LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def get_paths():
    """Return where the raw and cleaned files are saved."""
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    return data_dir / "raw_dataset.csv", data_dir / "cleaned_dataset.csv"


def download():
    """Download the dataset and combine its splits into one DataFrame."""
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG)
    frames = [
        split.to_pandas().assign(split=name) for name, split in dataset.items()
    ]
    return pd.concat(frames, ignore_index=True)


def save(df, path):
    """Save a DataFrame as CSV, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved %s rows to %s", len(df), path)


def load_raw(path, force=False):
    """Return the raw data, downloading it only if needed."""
    if path.exists() and not force:
        logger.info("Using existing raw data at %s", path)
        return pd.read_csv(path)

    logger.info("Downloading %s", DATASET_NAME)
    df = download()
    save(df, path)
    return df


def clean(df):
    """Return a cleaned copy of the data."""
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].str.strip().str.replace(r"\s+", " ", regex=True)
    df = df[df["text"] != ""]
    df = df.drop_duplicates(subset=["text", "label"])
    df = df.assign(label_name=df["label"].map(dict(enumerate(LABELS))))
    return df.reset_index(drop=True)


def main(force=False):
    """Run the whole pipeline."""
    raw_path, clean_path = get_paths()
    df = clean(load_raw(raw_path, force=force))
    save(df, clean_path)
    logger.info("Examples per label:\n%s", df["label_name"].value_counts())


def handler(event, context):
    """Entry point for AWS Lambda."""
    main(force=event.get("force", False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(force="--force" in sys.argv)