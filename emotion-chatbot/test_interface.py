import pytest
from sklearn.linear_model import LogisticRegression

import simple_interface
from classifier import EmotionClassifier
from train_model import build_pipeline, save_model


@pytest.fixture
def classifier(tmp_path):
    texts = ["i feel happy", "i feel sad"] * 3
    labels = ["joy", "sadness"] * 3
    path = tmp_path / "model.pkl"
    save_model(build_pipeline(LogisticRegression()).fit(texts, labels), path)
    return EmotionClassifier(path)


def test_classify_emotion(classifier):
    prediction = classifier.classify_emotion("  So   HAPPY today ")
    assert prediction.emotion == "joy"
    assert 0 < prediction.confidence <= 1


def test_unknown_words_give_no_prediction(classifier):
    assert classifier.classify_emotion("zzz qqq") is None


def test_empty_text_is_rejected(classifier):
    with pytest.raises(ValueError):
        classifier.classify_emotion("   ")


def test_respond_handles_empty_input(classifier):
    assert simple_interface.respond(classifier, "") == "Please type a sentence."


def test_run_loops_until_exit(classifier, monkeypatch, capsys):
    answers = iter(["i feel sad", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    simple_interface.run(classifier)

    output = capsys.readouterr().out
    assert "[Result] sadness" in output
    assert "Goodbye!" in output