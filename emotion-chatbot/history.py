"""Save the conversation to a file with timestamps."""

import logging
from pathlib import Path


def setup_history(path="logs/history.log"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))

    history = logging.getLogger("history")
    history.handlers = [handler]
    history.setLevel(logging.INFO)
    history.propagate = False  # keep the history out of the console