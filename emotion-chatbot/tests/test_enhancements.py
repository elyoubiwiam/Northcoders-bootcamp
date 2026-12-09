import pytest

import batch
import chatbot
from history import setup_history
from test_chatbot import FakeClassifier, FakeLanguageModel, make_bot


def test_reads_text_file_and_skips_blank_lines(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text("i am happy\n\ni am sad\n")
    assert batch.read_messages(path) == ["i am happy", "i am sad"]


def test_reads_csv_text_column(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("id,text\n1,i am happy\n")
    assert batch.read_messages(path) == ["i am happy"]


@pytest.mark.parametrize(
    "name, content",
    [("a.pdf", "x"), ("a.csv", "words\nx\n"), ("a.txt", "")],
)
def test_bad_files_give_a_clear_error(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content)
    with pytest.raises(ValueError):
        batch.read_messages(path)


def test_low_confidence_is_marked_unsure():
    results = batch.classify_messages(FakeClassifier(0.2), ["hmm"])
    assert results[0].startswith("unsure")


def test_style_changes_the_prompt():
    bot = chatbot.EmotionChatbot(FakeClassifier(), FakeLanguageModel(), "formal")
    assert "formal" in bot._reply_prompt


def test_history_is_saved(tmp_path):
    path = tmp_path / "history.log"
    setup_history(path)
    make_bot().reply("i am so happy")
    make_bot().reply("i want to die")

    saved = path.read_text()
    assert '"emotion": "joy"' in saved
    assert "want to die" not in saved