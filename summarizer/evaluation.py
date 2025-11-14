import re
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer


def clean_text(text: str) -> str:
    """
    Normalize text by lowering case and removing extra spaces/punctuation for evaluation.
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_bleu(reference: str, candidate: str) -> float:
    """
    Compute BLEU score between reference and candidate summaries.
    """
    reference_tokens = reference.split()
    candidate_tokens = candidate.split()

    smoothie = SmoothingFunction().method4  # Smooth to avoid zero scores
    return sentence_bleu(
        [reference_tokens],
        candidate_tokens,
        smoothing_function=smoothie,
        weights=(0.5, 0.5)  # Bigram precision
    )


def compute_rouge(reference: str, candidate: str) -> dict:
    """
    Compute ROUGE-1, ROUGE-2, and ROUGE-L scores between reference and candidate.
    """
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, candidate)

    return {
        "rouge1": scores["rouge1"].fmeasure,
        "rouge2": scores["rouge2"].fmeasure,
        "rougeL": scores["rougeL"].fmeasure
    }


def compression_ratio(original: str, summary: str) -> float:
    """
    Compute how much the text is compressed.
    ratio < 1 → summary is shorter.
    """
    if len(original) == 0:
        return 0.0
    return len(summary) / len(original)


def evaluate_summary(reference: str, candidate: str) -> dict:
    """
    Evaluate a candidate summary against a reference using multiple metrics.
    """
    reference_clean = clean_text(reference)
    candidate_clean = clean_text(candidate)

    return {
        "bleu": compute_bleu(reference_clean, candidate_clean),
        "rouge": compute_rouge(reference_clean, candidate_clean),
        "compression_ratio": compression_ratio(reference, candidate),
    }


# Wrapper so streamlit_app.py can use rouge_score directly
def rouge_score(reference: str, candidate: str) -> dict:
    """
    Wrapper to compute only ROUGE scores (for compatibility with streamlit_app.py).
    """
    return compute_rouge(reference, candidate)


if __name__ == "__main__":
    # Example usage
    reference_text = "Automatic text summarization condenses long text into shorter summaries while preserving meaning."
    candidate_text = "Text summarization creates short summaries of long text while keeping the meaning."

    results = evaluate_summary(reference_text, candidate_text)
    print("Evaluation Results:", results)
