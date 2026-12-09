"""Check that the real trained model loads and gets easy sentences right."""

from pathlib import Path

import pytest

from classifier import EmotionClassifier

MODEL_PATH = Path(__file__).parent.parent / "models" / "trained_model.pkl"

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="train the model first"
)


@pytest.fixture(scope="module")
def classifier():
    return EmotionClassifier(MODEL_PATH)


@pytest.mark.parametrize(
    "text, emotion",
    [
        ("i feel so happy", "joy"),
        ("i feel so sad", "sadness"),
        ("i feel so angry", "anger"),
        ("i feel so scared", "fear"),
    ],
)
def test_simple_predictions(classifier, text, emotion):
    assert classifier.classify_emotion(text).emotion == emotion