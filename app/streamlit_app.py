import streamlit as st
import os
import sys

# --- Ensure project root (TEXT_SUMMARIZER) is in sys.path ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Corrected imports
from summarizer.preprocessing import preprocess_pipeline, tokenize_pipeline
from summarizer.extractive import extractive_summary
from summarizer.abstractive import AbstractiveSummarizer
from summarizer.evaluation import rouge_score

# --- Streamlit App Config ---
st.set_page_config(page_title="Text Summarizer", layout="wide")

# --- Custom Modern CSS Styling ---
st.markdown("""
    <style>
        body {
            background: linear-gradient(120deg, #f6d365, #fda085);
            font-family: "Segoe UI", sans-serif;
        }
        .main {
            background-color: #ffffff;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0 6px 20px rgba(0,0,0,0.15);
        }
        .stTextArea textarea {
            font-size: 15px;
            line-height: 1.6;
            border-radius: 10px;
            border: 1px solid #ddd;
        }
        .summary-box {
            padding: 20px;
            border-radius: 12px;
            background: linear-gradient(120deg, #89f7fe, #66a6ff);
            color: #000;
            font-weight: 500;
            font-size: 16px;
            box-shadow: 0 4px 15px rgba(102,166,255,0.4);
        }
        .rouge-box {
            padding: 15px;
            border-radius: 12px;
            background: linear-gradient(120deg, #fddb92, #d1fdff);
            border: none;
            font-size: 15px;
            color: #333;
            box-shadow: 0 4px 12px rgba(253,187,45,0.3);
        }
        .stButton>button {
            background: linear-gradient(90deg, #ff758c, #ff7eb3);
            color: white;
            border-radius: 8px;
            border: none;
            padding: 0.6em 1.2em;
            font-size: 15px;
            font-weight: bold;
            transition: 0.3s;
        }
        .stButton>button:hover {
            background: linear-gradient(90deg, #ff7eb3, #ff758c);
            transform: scale(1.05);
        }
        .title {
            text-align: center;
            font-size: 32px;
            font-weight: 700;
            background: -webkit-linear-gradient(45deg, #f857a6, #ff5858);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 20px;
        }
    </style>
""", unsafe_allow_html=True)

# --- Title ---
st.markdown("<h1 class='title'>✨ AI Text Summarizer ✨</h1>", unsafe_allow_html=True)
st.write("Upload a text file and generate **Extractive** or **Abstractive** summaries with smart evaluation metrics.")

# --- Sidebar Controls ---
with st.sidebar:
    st.header("⚙️ Settings")
    method = st.radio("Summarization Method", ["Extractive", "Abstractive"])
    num_sentences = st.slider("Extractive: Number of Sentences", 1, 10, 3)
    max_len = st.slider("Abstractive: Max Length", 50, 200, 100)
    min_len = st.slider("Abstractive: Min Length", 10, 100, 30)

# --- File Upload Section ---
uploaded_file = st.file_uploader("📂 Upload a `.txt` file", type=["txt"])

if uploaded_file is not None:
    try:
        # Read uploaded file
        text = uploaded_file.read().decode("utf-8")

        # --- Preprocessing ---
        cleaned_text = preprocess_pipeline(text)
        sentences = tokenize_pipeline(cleaned_text)

        # --- Generate Summary Button ---
        if st.button("🚀 Generate Summary"):
            if method == "Extractive":
                summary = extractive_summary(sentences, num_sentences=num_sentences)
            else:
                abstracter = AbstractiveSummarizer()
                summary = abstracter.summarize(text, max_length=max_len, min_length=min_len)

            # --- Display Results in Two Columns ---
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("📄 Original Text")
                st.text_area("Uploaded Content", text, height=300)

            with col2:
                st.subheader("✂️ Summarized Text")
                st.markdown(f"<div class='summary-box'>{summary}</div>", unsafe_allow_html=True)

            # --- Evaluation (ROUGE) ---
            st.subheader("📊 Evaluation Metrics (ROUGE)")
            scores = rouge_score(summary, text)
            st.markdown(f"<div class='rouge-box'>{scores}</div>", unsafe_allow_html=True)

            # --- Download Button ---
            st.download_button(
                label="💾 Download Summary",
                data=summary,
                file_name="summary.txt",
                mime="text/plain"
            )

    except Exception as e:
        st.error(f"⚠️ An error occurred: {e}")

else:
    st.info("👆 Please upload a `.txt` file to continue.")
