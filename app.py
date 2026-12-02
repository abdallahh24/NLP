import json
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "saved_models" / "bert_sentiment_model"
LABELS_FILE = ROOT / "saved_models" / "bert_label_config.json"


@st.cache_resource
def load_model():
    with LABELS_FILE.open(encoding="utf-8") as f:
        labels = json.load(f)["id2label"]

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR), local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR), local_files_only=True
    )
    model.eval()
    return tokenizer, model, labels


st.title("Tweet Sentiment")
text = st.text_area("Enter a tweet", height=150)

if st.button("Analyze sentiment", type="primary", disabled=not text.strip()):
    tokenizer, model, labels = load_model()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )

    with torch.inference_mode():
        probabilities = torch.softmax(model(**inputs).logits[0], dim=-1)

    scores = {
        labels[str(i)]: float(score)
        for i, score in enumerate(probabilities)
    }
    prediction = max(scores, key=scores.get)

    st.subheader(f"Sentiment: {prediction}")
    for label, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
        st.write(f"{label}: {score:.1%}")