# test/test_extractive.py

import pytest
from src import extractive


def test_basic_extractive_summary():
    text = (
        "Artificial Intelligence is transforming industries. "
        "Machine learning allows computers to learn from data. "
        "Natural Language Processing enables human-computer interaction. "
        "Computer vision powers image recognition."
    )

    summary = extractive.summarize_extractive(text, num_sentences=2)

    assert isinstance(summary, str)
    assert len(summary.split(".")) - 1 == 2  # should return exactly 2 sentences


def test_empty_input():
    text = ""
    summary = extractive.summarize_extractive(text, num_sentences=2)
    assert summary == ""


def test_non_string_input():
    with pytest.raises(ValueError):
        extractive.summarize_extractive(12345, num_sentences=2)


def test_large_num_sentences():
    text = "Sentence one. Sentence two. Sentence three."
    summary = extractive.summarize_extractive(text, num_sentences=10)

    # should not exceed original number of sentences
    assert summary.count(".") <= 3


@pytest.mark.parametrize("num_sentences", [1, 2, 3])
def test_different_summary_lengths(num_sentences):
    text = (
        "Data science combines statistics, programming, and domain knowledge. "
        "It is used in business, healthcare, and research. "
        "Big data technologies help scale analytics. "
        "Visualization is key for decision-making."
    )

    summary = extractive.summarize_extractive(text, num_sentences=num_sentences)

    assert isinstance(summary, str)
    # count sentences by periods
    assert summary.count(".") == num_sentences
