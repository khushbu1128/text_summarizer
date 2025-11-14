#!/bin/bash

# -------------------------------
# Run Script for Text Summarizer
# -------------------------------

# Exit on error
set -e

# Activate virtual environment (update path if different)
if [ -d "venv" ]; then
  source venv/bin/activate
elif [ -d ".venv" ]; then
  source .venv/bin/activate
else
  echo "⚠️ No virtual environment found. Please create one with 'python -m venv venv'."
  exit 1
fi

# Export environment variables (optional)
export PYTHONPATH=$(pwd)

# Run Streamlit app
echo "🚀 Starting Text Summarizer App..."
streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0
