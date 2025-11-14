from src import extractive
from summarizer.preprocessing import tokenize_pipeline


def summarize_extractive(text, num_sentences: int = 3, preprocess: bool = False) -> str:
    """
    Generate an extractive summary of the given text.

    Args:
        text (str or list): Input raw text or list of sentences.
        num_sentences (int): Number of sentences to extract.
        preprocess (bool): Whether to run preprocessing pipeline first.

    Returns:
        str: Extractive summary.
    """
    if isinstance(text, list):
        sentences = text
        input_text = " ".join(sentences)  # already a list of sentences
    elif isinstance(text, str):
        input_text = text   # keep raw text (don’t preprocess heavily)
    else:
        raise ValueError("Input must be a string or list of strings")

    # Extractive summarization
    summary_sentences = extractive.summarize_extractive(input_text, num_sentences=num_sentences)

    return summary_sentences


def compare_extractive_lengths(text, lengths: list = [1, 2, 3]) -> dict:
    """
    Generate summaries with different sentence counts for comparison.

    Args:
        text (str or list): Input raw text or list of sentences.
        lengths (list): List of sentence counts.

    Returns:
        dict: Mapping of {num_sentences: summary}.
    """
    results = {}
    for n in lengths:
        results[n] = summarize_extractive(text, num_sentences=n)
    return results


# Alias for compatibility
extractive_summary = summarize_extractive
