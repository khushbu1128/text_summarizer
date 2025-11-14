
"""
Project configuration settings.
All modules should import from here instead of hardcoding constants.
"""

import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
NOTEBOOKS_DIR = os.path.join(BASE_DIR, "notebooks")

# --- Preprocessing ---
DEFAULT_LANGUAGE = "english"
REMOVE_STOPWORDS = True
LOWERCASE_TEXT = True

# --- Extractive Summarization ---
EXTRACTIVE_SUMMARY_RATIO = 0.3   # keep 30% of sentences by default
MAX_EXTRACTIVE_SENTENCES = 5

# --- Abstractive Summarization ---
MODEL_NAME = "t5-small"  # HuggingFace model
MAX_ABS_LENGTH = 100
MIN_ABS_LENGTH = 30
USE_GPU = True

# --- Evaluation ---
ROUGE_METRICS = ["rouge1", "rouge2", "rougeL"]

# --- Streamlit App ---
APP_TITLE = "Text Summarizer"
APP_DESCRIPTION = "Upload text and generate **Extractive** or **Abstractive** summaries."

