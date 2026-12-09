"""Classify every message in a .txt or .csv file."""

import csv
from pathlib import Path

from chatbot import MIN_CONFIDENCE


def read_messages(path):
    """Return the messages from a text file or a CSV with a "text" column."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".txt", ".csv"):
        raise ValueError("Please use a .txt or .csv file.")
    if not path.is_file():
        raise ValueError(f"I can't find the file {path}.")

    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            if suffix == ".txt":
                lines = f.read().splitlines()
            else:
                reader = csv.DictReader(f)
                if "text" not in (reader.fieldnames or []):
                    raise ValueError('The CSV file needs a column called "text".')
                lines = [row["text"] or "" for row in reader]
    except UnicodeDecodeError:
        raise ValueError("The file must be saved as UTF-8 text.")

    messages = [line.strip() for line in lines if line.strip()]
    if not messages:
        raise ValueError("The file has no messages in it.")
    return messages


def classify_messages(classifier, messages):
    """Return one formatted result line for each message."""
    results = []
    for message in messages:
        prediction = classifier.classify_emotion(message)
        if prediction is None or prediction.confidence < MIN_CONFIDENCE:
            label, confidence = "unsure", "-"
        else:
            label, confidence = prediction.emotion, f"{prediction.confidence:.0%}"
        results.append(f"{label:<10}{confidence:>5}  {message}")
    return results