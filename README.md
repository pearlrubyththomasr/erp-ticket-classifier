# Intelligent ERP Ticket Classifier & Resolver

## Overview
AI-based ticket triaging system using RAG.

## Features
- Module classification (FI, MM, SD, HR)
- Semantic retrieval using FAISS
- Resolution suggestion system
- Streamlit UI

## Tech Stack
Python, FAISS, Sentence Transformers, HuggingFace, Streamlit

## Run Locally

```bash
pip install -r requirements.txt
python scripts/generate_data.py
python scripts/build_index.py
streamlit run app/main.py

Architecture
Classification → HuggingFace
Embedding → Sentence Transformers
Retrieval → FAISS
