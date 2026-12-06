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


def test_count_tokens_exercise_example():
    tokens = ["the", "cat", "in", "the", "hat"]
    expected = {"the": 2, "cat": 1, "in": 1, "hat": 1}
    assert Tokeniser().count_tokens(tokens) == expected


def test_count_tokens_empty_list():
    assert Tokeniser().count_tokens([]) == {}


def test_count_tokens_all_same_token():
    assert Tokeniser().count_tokens(["a", "a", "a"]) == {"a": 3}

def test_sort_vocab_most_frequent_first():
    counts = {"the": 2, "cat": 1, "in": 1, "hat": 1}
    result = Tokeniser().sort_vocab(counts)
    assert result[0] == ("the", 2)
    assert sorted(result) == sorted(counts.items())


def test_sort_vocab_orders_by_count():
    counts = {"a": 1, "b": 3, "c": 2}
    assert Tokeniser().sort_vocab(counts) == [("b", 3), ("c", 2), ("a", 1)]


def test_sort_vocab_empty_dict():
    assert Tokeniser().sort_vocab({}) == []