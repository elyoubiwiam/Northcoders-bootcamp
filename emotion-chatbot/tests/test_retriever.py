import pytest

import chatbot
import retriever
from test_chatbot import FakeClassifier


class FakeEmbedder:
    """Counts two words, so similar texts get similar vectors."""

    def encode(self, texts):
        return [[t.count("exam") + 0.01, t.count("dog") + 0.01] for t in texts]


class RecordingModel:
    def generate(self, system_prompt, user_prompt):
        self.prompt = user_prompt
        return "Good luck."


def test_chunks_overlap():
    chunks = retriever.chunk_text("a b c d e f", size=4, overlap=2)
    assert chunks == ["a b c d", "c d e f"]


def test_loads_every_text_file_in_a_folder(tmp_path):
    (tmp_path / "a.txt").write_text("first")
    (tmp_path / "b.txt").write_text("second")
    assert retriever.load_chunks(tmp_path) == ["first", "second"]


def test_missing_knowledge_gives_an_error(tmp_path):
    with pytest.raises(ValueError):
        retriever.load_chunks(tmp_path / "nothing")


def test_search_returns_the_closest_chunk():
    store = retriever.Retriever(["about a dog", "about an exam"], FakeEmbedder())
    assert store.search("my exam is soon", top_k=1) == ["about an exam"]


def test_context_is_given_to_the_language_model():
    store = retriever.Retriever(["exam advice"], FakeEmbedder())
    model = RecordingModel()
    bot = chatbot.EmotionChatbot(FakeClassifier(), model, retriever=store)
    bot.reply("my exam is today")
    assert "exam advice" in model.prompt