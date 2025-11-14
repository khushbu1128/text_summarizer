from src import preprocessing


def preprocess_pipeline(text: str, remove_stopwords_flag: bool = True) -> str:
    """
    Complete preprocessing pipeline for text summarization:
    - Lowercase
    - Remove punctuation
    - Remove stopwords (optional)
    - Stemming

    Args:
        text (str): Input raw text.
        remove_stopwords_flag (bool): Whether to remove stopwords.

    Returns:
        str: Cleaned and preprocessed text.
    """
    if not isinstance(text, str):
        raise ValueError("Input must be a string")

    # Step 1: lowercase
    text = preprocessing.lowercase_text(text)

    # Step 2: remove punctuation
    text = preprocessing.remove_punctuation(text)

    # Step 3: remove stopwords (optional)
    if remove_stopwords_flag:
        from nltk.corpus import stopwords
        stop_words = set(stopwords.words("english"))
        text = preprocessing.remove_stopwords(text, stop_words)

    # Step 4: stemming
    text = preprocessing.stem_text(text)

    return text


def tokenize_pipeline(text: str) -> list:
    """
    Tokenize text after preprocessing.
    """
    if not isinstance(text, str):
        raise ValueError("Input must be a string")

    cleaned_text = preprocess_pipeline(text)
    tokens = preprocessing.tokenize_text(cleaned_text)
    return tokens
