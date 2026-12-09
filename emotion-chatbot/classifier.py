"""Load the trained model and classify the emotion in a piece of text."""

import logging
import os
import pickle
from typing import NamedTuple

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = os.environ.get("MODEL_PATH", "models/trained_model.pkl")


class Prediction(NamedTuple):
    emotion: str
    confidence: float


class EmotionClassifier:
    def __init__(self, model_path=DEFAULT_MODEL_PATH):
        # Only load pickle files you trust.
        with open(model_path, "rb") as f:
            self._model = pickle.load(f)
        logger.debug("Loaded model from %s", model_path)

    def classify_emotion(self, text):
        """Return a Prediction, or None if the model knows none of the words."""
        if not isinstance(text, str):
            raise TypeError("Text must be a string.")
        text = " ".join(text.split())
        if not text:
            raise ValueError("Text must not be empty.")

        if self._model["tfidf"].transform([text]).nnz == 0:
            logger.debug("No known words in %r", text)
            return None

        probabilities = self._model.predict_proba([text])[0]
        scores = dict(zip(self._model.classes_, probabilities.round(3).tolist()))
        logger.debug("Scores for %r: %s", text, scores)

        best = probabilities.argmax()
        return Prediction(str(self._model.classes_[best]), float(probabilities[best]))