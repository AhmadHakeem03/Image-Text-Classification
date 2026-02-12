import os
import io
import time
import hashlib
from datetime import datetime
import pickle
import numpy as np
import streamlit as st
import pandas as pd
from PIL import Image
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from image_caption import classify_image
import re

# ==============================
# Config & Constants
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "inference_log.csv")

# ==============================
# Helpers
# ==============================

def _ensure_db_exists():
    if not os.path.exists(DB_PATH):
        df = pd.DataFrame([
            {
                "timestamp": [],
                "image_name": [],
                "image_sha1": [],
                "caption": [],
                "predicted_label": [],
                "confidence": [],
            }
        ])
        # Create empty CSV with header
        df = df.iloc[0:0]
        df.to_csv(DB_PATH, index=False)


def _append_log_row(row: dict):
    _ensure_db_exists()
    df = pd.DataFrame([row])
    df.to_csv(DB_PATH, mode="a", header=not os.path.getsize(DB_PATH), index=False)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")

model = load_model(
    os.path.join(MODEL_DIR, "lstm_model.h5"),
    compile=False)

def _sha1_bytes(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()

with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "rb") as f:
    tokenizer = pickle.load(f)

with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
    label_encoder = pickle.load(f)

with open(os.path.join(MODEL_DIR, "model_metadata.pkl"), "rb") as f:
    metadata = pickle.load(f)

# NLTK setup
required_tokenizers = ['punkt', 'punkt_tab']
for tk in required_tokenizers:
    try:
        nltk.data.find(f'tokenizers/{tk}')
    except LookupError:
        try:
            nltk.download(tk, quiet=True)
        except Exception:
            pass

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english')).union(ENGLISH_STOP_WORDS)
ps = PorterStemmer()

max_length = metadata.get("max_length", 100)

st.set_page_config(page_title="Image Caption + Toxic Classifier", layout="wide")
st.title("🖼️ Image Caption → 🧪 Text Classifier")
st.write(
    "Upload images to generate captions using BLIP, then classify the caption using your saved LSTM model. Each inference is logged to a CSV database."
)

with st.sidebar:
    st.header("Upload Images")
    uploaded_files = st.file_uploader(
        "Choose image files",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
    )
    show_log = st.checkbox("Show inference log", value=True)

    st.markdown("---")
    st.header("Text Classifier")
    text_input = st.text_area("Enter text to classify", height=120, placeholder="Type a sentence…")
    classify_text = st.button("Classify Text")

if uploaded_files:
    cols = st.columns(min(3, len(uploaded_files)))
    for idx, upl in enumerate(uploaded_files):
        try:
            img_bytes = upl.read()
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            result = classify_image(image)

            # Display
            with cols[idx % len(cols)]:
                st.image(image, use_column_width=True)
                st.markdown(f"**Caption:** {result['caption']}")
                st.markdown(
                    f"**Prediction:** {result['label']}  \\n                    **Confidence:** {result['confidence']:.4f}"
                )

            # Log
            row = {
                "timestamp": datetime.utcnow().isoformat(),
                "image_name": getattr(upl, "name", f"upload_{idx}"),
                "image_sha1": _sha1_bytes(img_bytes),
                "caption": result["caption"],
                "predicted_label": result["label"],
                "confidence": result["confidence"],
            }
            _append_log_row(row)

        except Exception as e:
            st.error(f"Failed to process {getattr(upl, 'name', 'image')}: {e}")
else:
    st.info("Upload one or more images from the sidebar to begin.")

# Text classification handling
if 'classify_text' in locals() and classify_text:
    if text_input and text_input.strip():
        try:
            label, conf = predict_text(text_input)
            st.subheader("🧪 Text Classification Result")
            st.markdown(f"**Text:** {text_input}")
            st.markdown(f"**Prediction:** {label}")
            st.markdown(f"**Confidence:** {conf:.4f}")

            # Log: reuse caption column to store input text, keep image fields empty
            row = {
                "timestamp": datetime.utcnow().isoformat(),
                "image_name": "",
                "image_sha1": "",
                "caption": text_input,
                "predicted_label": label,
                "confidence": conf,
            }
            _append_log_row(row)
        except Exception as e:
            st.error(f"Failed to classify text: {e}")
    else:
        st.warning("Please enter some text to classify.")

# Show log
if show_log and os.path.exists(DB_PATH):
    st.subheader("📜 Inference Log")
    try:
        log_df = pd.read_csv(DB_PATH)
        st.dataframe(log_df.tail(100), use_container_width=True)
        st.download_button(
            label="Download log CSV",
            data=log_df.to_csv(index=False),
            file_name="inference_log.csv",
            mime="text/csv",
        )
    except Exception as e:
        st.warning(f"Could not read log: {e}")
