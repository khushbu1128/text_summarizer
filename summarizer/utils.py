from src import preprocessing, extractive, abstractive


def preprocess_input(text: str) -> str:
    """
    Apply preprocessing pipeline:
    - lowercase
    - remove punctuation
    - strip extra spaces
    """
    text = preprocessing.lowercase_text(text)
    text = preprocessing.remove_punctuation(text)
    text = " ".join(text.split())  # normalize spaces
    return text


def get_extractive_summary(text: str, num_sentences: int = 3) -> str:
    """
    Generate an extractive summary of the text.
    """
    return extractive.summarize_extractive(text, num_sentences=num_sentences)


def get_abstractive_summary(text: str, max_length: int = 50, min_length: int = 10) -> str:
    """
    Generate an abstractive summary of the text.
    """
    return abstractive.summarize_text(text, max_length=max_length, min_length=min_length)


def compare_summaries(text: str, num_sentences: int = 3, max_length: int = 50, min_length: int = 10) -> dict:
    """
    Generate both extractive and abstractive summaries for comparison.
    """
    extractive_summary = get_extractive_summary(text, num_sentences=num_sentences)
    abstractive_summary = get_abstractive_summary(text, max_length=max_length, min_length=min_length)

    return {
        "extractive": extractive_summary,
        "abstractive": abstractive_summary,
    }
