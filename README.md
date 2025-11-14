# 📝 Text Summarizer (Extractive + Abstractive)

A web-based **Text Summarizer** built using **Streamlit**, supporting both **Extractive** and **Abstractive** summarization techniques.  
- **Extractive Summary** → Selects the most relevant sentences using TF-IDF + cosine similarity and Sumy.  
- **Abstractive Summary** → Generates new summaries using Hugging Face Transformer models.

---

## 🚀 Features
- Upload or paste text for summarization
- Extractive summarization using:
  - TF-IDF + Cosine Similarity
  - Sumy LSA/LexRank algorithms
- Abstractive summarization using Hugging Face models (`facebook/bart-large-cnn`, `t5-small`, etc.)
- Clean and simple **Streamlit UI**
- Adjustable summary length

---

## 🛠️ Tech Stack
- **Frontend**: Streamlit  
- **NLP & ML**: NLTK, scikit-learn, Sumy  
- **Deep Learning**: Hugging Face Transformers, PyTorch  

---