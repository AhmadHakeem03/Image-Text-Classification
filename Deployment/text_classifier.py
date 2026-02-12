import os
import re
import pickle
import warnings
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==============================
# Load Saved Assets (once per process)
# ==============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")

model = load_model(
    os.path.join(MODEL_DIR, "lstm_model.h5"),
    compile=False
)

with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "rb") as f:
    tokenizer = pickle.load(f)

with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
    label_encoder = pickle.load(f)

with open(os.path.join(MODEL_DIR, "model_metadata.pkl"), "rb") as f:
    metadata = pickle.load(f)

max_length = metadata.get("max_length", 100)

print("Text model and assets loaded successfully.\n")

required_tokenizers = ['punkt', 'punkt_tab']
for tk in required_tokenizers:
    try:
        nltk.data.find(f'tokenizers/{tk}')
    except LookupError:
        try:
            nltk.download(tk, quiet=True)
        except Exception:
            warnings.warn(f"Could not download NLTK tokenizer: {tk}")

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english')).union(ENGLISH_STOP_WORDS)
ps = PorterStemmer()

def preprocess_text(text):
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    try:
        tokens = nltk.word_tokenize(text)
    except LookupError:
        tokens = re.findall(r"\b[a-zA-Z]+\b", text)

    tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
    stems = [ps.stem(t) for t in tokens]

    return " ".join(stems)


def predict_text(text):
    cleaned = preprocess_text(text)
    sequence = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(
        sequence,
        maxlen=max_length,
        padding='post',
        truncating='post'
    )
    prediction = model.predict(padded, verbose=0)
    predicted_index = np.argmax(prediction, axis=1)[0]
    predicted_label = label_encoder.inverse_transform([predicted_index])[0]
    confidence = float(np.max(prediction))
    return predicted_label, confidence
