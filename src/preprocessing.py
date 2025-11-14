import re
from typing import List
import nltk

# Download required resources (run only once)
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer


def lowercase_text(text: str) -> str:
    """
    Convert text to lowercase.
    """
    if not isinstance(text, str):
        raise ValueError("Input must be a string")
    return text.lower()


def remove_punctuation(text: str) -> str:
    """
    Remove punctuation and special characters from text.
    """
    if not isinstance(text, str):
        raise ValueError("Input must be a string")
    return re.sub(r"[^\w\s]", "", text)


def remove_stopwords(text: str, stopwords: set) -> str:
    """
    Remove stopwords from the given text.
    """
    if not isinstance(text, str):
        raise ValueError("Input must be a string")

    words = text.split()
    filtered_words = [word for word in words if word.lower() not in stopwords]
    return " ".join(filtered_words)


def tokenize_text(text: str) -> List[str]:
    """
    Tokenize text into a list of words.
    """
    if not isinstance(text, str):
        raise ValueError("Input must be a string")
    return word_tokenize(text)


def stem_text(text: str) -> str:
    """
    Apply Porter stemming to all words in the text.
    """
    if not isinstance(text, str):
        raise ValueError("Input must be a string")

    ps = PorterStemmer()
    words = text.split()
    stemmed_words = [ps.stem(word) for word in words]
    return " ".join(stemmed_words)
