# test/test_abstractive.py

import pytest
from src import abstractive


def test_summarize_short_text():
    text = "Artificial Intelligence is transforming industries by automating tasks."
    summary = abstractive.summarize_text(text, max_length=20, min_length=5)

    assert isinstance(summary, str)
    assert len(summary.split()) >= 5
    assert len(summary.split()) <= 20


def test_summarize_long_text():
    text = (
        "Natural Language Processing (NLP) is a subfield of artificial intelligence "
        "that focuses on the interaction between computers and human languages. "
        "It enables tasks such as machine translation, sentiment analysis, "
        "chatbots, and summarization. NLP combines linguistics, computer science, "
        "and deep learning techniques to process and generate human language."
    )
    summary = abstractive.summarize_text(text, max_length=30, min_length=10)

    assert isinstance(summary, str)
    assert 10 <= len(summary.split()) <= 30


def test_empty_input():
    text = ""
    summary = abstractive.summarize_text(text)
    assert summary == ""


def test_non_string_input():
    with pytest.raises(ValueError):
        abstractive.summarize_text(12345)


@pytest.mark.parametrize("max_len,min_len", [
    (50, 10),
    (30, 5),
    (15, 5)
])
def test_length_constraints(max_len, min_len):
    text = (
        "Deep learning has revolutionized computer vision, natural language "
        "processing, and many other fields. It leverages neural networks with "
        "multiple layers to learn hierarchical representations of data."
    )
    summary = abstractive.summarize_text(text, max_length=max_len, min_length=min_len)

    assert min_len <= len(summary.split()) <= max_len
