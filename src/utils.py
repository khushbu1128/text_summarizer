import re
from typing import List


def clean_text(text: str) -> str:
    """
    Clean the input text by:
    - removing special characters
    - removing extra spaces
    - converting to lowercase
    """
    if not isinstance(text, str):
        raise ValueError("Input must be a string")

    # Remove non-alphanumeric characters (keep spaces)
    text = re.sub(r"[^A-Za-z0-9\s]", "", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Convert to lowercase
    return text.lower()


def word_count(text: str) -> int:
    """
    Count number of unique words in text.
    """
    if not text:
        return 0
    words = clean_text(text).split()
    return len(words)


def dummy_summarizer(text: str, max_sentences: int = 2) -> str:
    """
    A simple baseline summarizer:
    - Splits text into sentences
    - Returns the first N sentences
    """
    if not text:
        return ""

    # Split by period, question mark, or exclamation
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    summary = " ".join(sentences[:max_sentences]).strip()

    return summary
