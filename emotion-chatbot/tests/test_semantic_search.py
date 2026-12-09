"""Check retrieval with the real embedding model."""

import pytest

from retriever import Retriever

pytest.importorskip("sentence_transformers")

DOCUMENTS = [
    "Feeling worried before an exam is very common.",
    "Dogs need a walk every day.",
    "Pasta should be cooked in salted water.",
]


def test_finds_the_related_document():
    matches = Retriever(DOCUMENTS).search("i am nervous about my test", top_k=1)
    assert matches == [DOCUMENTS[0]]