from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch

# Load model and tokenizer once at module level (for efficiency)
_model_name = "t5-small"
_tokenizer = T5Tokenizer.from_pretrained(_model_name)
_model = T5ForConditionalGeneration.from_pretrained(_model_name)


def summarize_text(text: str, max_length: int = 50, min_length: int = 10) -> str:
    """
    Generate an abstractive summary of the given text using a pretrained T5 model.

    Args:
        text (str): Input text to summarize.
        max_length (int): Maximum length of the summary (in tokens).
        min_length (int): Minimum length of the summary (in tokens).

    Returns:
        str: Abstractive summary of the input text.
    """
    if not isinstance(text, str):
        raise ValueError("Input must be a string")

    text = text.strip()
    if not text:
        return ""

    # Prepend "summarize:" as required for T5 summarization
    input_text = "summarize: " + text

    # Tokenize input
    inputs = _tokenizer.encode(
        input_text,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    # Generate summary
    summary_ids = _model.generate(
        inputs,
        max_length=max_length,
        min_length=min_length,
        length_penalty=2.0,
        num_beams=4,
        early_stopping=True
    )

    # Decode summary
    summary = _tokenizer.decode(summary_ids[0], skip_special_tokens=True)

    return summary
