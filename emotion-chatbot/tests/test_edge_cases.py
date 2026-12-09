import pytest
from sklearn.linear_model import LogisticRegression

from classifier import EmotionClassifier
from train_model import build_pipeline, save_model


@pytest.fixture
def classifier(tmp_path):
    path = tmp_path / "model.pkl"
    pipeline = build_pipeline(LogisticRegression())
    save_model(pipeline.fit(["happy", "sad"], ["joy", "sadness"]), path)
    return EmotionClassifier(path)


@pytest.mark.parametrize("value", [None, 42, ["i am happy"]])
def test_non_text_input_is_rejected(classifier, value):
    with pytest.raises(TypeError):
        classifier.classify_emotion(value)


@pytest.mark.parametrize("text", ["12345", "!!!", "🙂"])
def test_text_without_known_words(classifier, text):
    assert classifier.classify_emotion(text) is None


def test_missing_model_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        EmotionClassifier(tmp_path / "missing.pkl")