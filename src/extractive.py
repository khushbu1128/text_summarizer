import re
from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


def _split_sentences(text: str) -> List[str]:
    """
    Split text into sentences using regex.
    """
    # Split by ., !, ?
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def summarize_extractive(text: str, num_sentences: int = 3) -> str:
    """
    Generate an extractive summary by selecting top N sentences using TF-IDF scoring.

    Args:
        text (str): Input text to summarize.
        num_sentences (int): Number of sentences to extract.

    Returns:
        str: Extractive summary containing top N sentences.
    """
    if not isinstance(text, str):
        raise ValueError("Input must be a string")

    text = text.strip()
    if not text:
        return ""

    sentences = _split_sentences(text)
    if len(sentences) == 0:
        return ""

    # If requested sentences >= total, return all
    if num_sentences >= len(sentences):
        return " ".join(sentences)

    # Compute TF-IDF for sentences
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(sentences)

    # Compute sentence scores (sum of TF-IDF values)
    scores = np.array(tfidf_matrix.sum(axis=1)).ravel()

    # Rank sentences by score
    ranked_indices = np.argsort(scores)[::-1]

    # Pick top num_sentences
    selected_indices = sorted(ranked_indices[:num_sentences])

    # Join back into summary
    summary_sentences = [sentences[i] for i in selected_indices]
    summary = " ".join(summary_sentences)

    return summary
