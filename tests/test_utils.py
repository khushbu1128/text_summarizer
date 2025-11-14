import pytest
from src import utils

def test_clean_text():
    text = "Hello!!! This   is a    test...   "
    cleaned = utils.clean_text(text)
    assert isinstance(cleaned, str)
    assert "  " not in cleaned  # no double spaces
    assert cleaned.lower() == "hello this is a test"

def test_word_count():
    text = "This is a simple test"
    count = utils.word_count(text)
    assert isinstance(count, int)
    assert count == 5

def test_dummy_summarizer():
    text = "Natural Language Processing enables computers to understand human language."
    summary = utils.dummy_summarizer(text, max_sentences=1)
    assert isinstance(summary, str)
    assert len(summary.split(".")) <= 2  # max one sentence + empty after last period

@pytest.mark.parametrize("text, expected", [
    ("", 0),
    ("One two three", 3),
    ("Repeated repeated repeated", 3)
])
def test_word_count_parametrized(text, expected):
    assert utils.word_count(text) == expected
