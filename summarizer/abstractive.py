from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM


class AbstractiveSummarizer:
    """
    Abstractive Summarizer using Hugging Face Transformers.
    Default model: facebook/bart-large-cnn (can be replaced with T5, Pegasus, etc.).
    """

    def __init__(self, model_name: str = "facebook/bart-large-cnn", device: int = -1):
        """
        Initialize the summarizer.

        Args:
            model_name (str): Hugging Face model name.
            device (int): -1 for CPU, 0 or higher for GPU.
        """
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.summarizer = pipeline(
            "summarization", model=self.model, tokenizer=self.tokenizer, device=device
        )

    def summarize(self, text: str, max_length: int = 150, min_length: int = 40, do_sample: bool = False) -> str:
        """
        Generate an abstractive summary.

        Args:
            text (str): Input document.
            max_length (int): Maximum tokens in summary.
            min_length (int): Minimum tokens in summary.
            do_sample (bool): Whether to use sampling (adds randomness).

        Returns:
            str: Abstractive summary.
        """
        if not text or not text.strip():
            return ""

        summary = self.summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=do_sample
        )
        return summary[0]["summary_text"]


if __name__ == "__main__":
    # 🔹 Example usage
    document = (
        "Automatic text summarization is the process of shortening a text "
        "while retaining its key information and meaning. "
        "It can be done using extractive or abstractive methods."
    )

    abs_sum = AbstractiveSummarizer()
    result = abs_sum.summarize(document)
    print("Generated Summary:", result)
