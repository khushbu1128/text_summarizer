# test/test_preprocessing.py

import pytest
from src import preprocessing


def test_lowercase_text():
    text = "ThiS IS A TeST"
    processed = preprocessing.lowercase_text(text)
    assert processed == "this is a test"


def test_remove_punctuation():
    text = "Hello, world!!! This is: a test..."
    cleaned = preprocessing.remove_punctuation(text)
    assert "," not in cleaned
    assert "!" not in cleaned
    assert ":" not in cleaned
    assert "..." not in cleaned


def test_remove_stopwords():
    text = "This is a simple example"
    stopwords = {"this", "is", "a"}
    filtered = preprocessing.remove_stopwords(text, stopwords)
    assert all(word not in stopwords for word in filtered.split())
    assert filtered == "simple example"


def test_tokenize_text():
    text = "Natural Language Processing"
    tokens = preprocessing.tokenize_text(text)
    assert isinstance(tokens, list)
    assert tokens == ["Natural", "Language", "Processing"]


def test_stem_text():
    text = "running runs runner"
    stemmed = preprocessing.stem_text(text)
    # assuming stemming reduces to "run"
    assert "run" in stemmed


@pytest.mark.parametrize("input_text,expected", [
    ("", ""),  # empty input
    ("!!!", ""),  # only punctuation
    ("Data Science", "data science"),  # lowercase check
])
def test_edge_cases(input_text, expected):
    processed = preprocessing.lowercase_text(
        preprocessing.remove_punctuation(input_text)
    )
    assert processed == expected
