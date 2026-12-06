from tokeniser import Tokeniser


def test_splits_two_words():
    assert Tokeniser().tokenise("hello world") == ["hello", "world"]

def test_lowercases_words():
    assert Tokeniser().tokenise("Hello WORLD") == ["hello", "world"]


def test_removes_punctuation():
    assert Tokeniser().tokenise("hello, world!") == ["hello", "world"]


def test_exercise_example():
    text = "The world says hello to the world."
    expected = ["the", "world", "says", "hello", "to", "the", "world"]
    assert Tokeniser().tokenise(text) == expected


def test_only_punctuation_gives_empty_list():
    assert Tokeniser().tokenise("...!?") == []