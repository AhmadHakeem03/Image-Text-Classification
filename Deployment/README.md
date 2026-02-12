# Toxic Category Inference (Deployment)

This folder provides a small CLI script to classify a single sentence using the trained LSTM model and the preprocessing workflow (lowercasing, cleanup, NLTK tokenization, stopword removal, stemming).

## Setup

Install dependencies (Windows PowerShell example):

```
python -m pip install -r Deployment/requirements.txt
```

The first run may download small NLTK resources (punkt, stopwords).

## Run

Classify an inline sentence:

```
python Deployment/main.py "You are amazing and kind!"
```

Or run without args and type when prompted:

```
python Deployment/main.py
```

## Streamlit App (Image → Caption → Classify)

Launch the web app to upload images, generate captions with BLIP, and classify the captions using the saved LSTM model. Each inference is appended to a CSV database.

```
streamlit run Deployment/app.py
```

Notes:
- The first run will download the BLIP captioning model from Hugging Face ("Salesforce/blip-image-captioning-base"). This may take several minutes.
- Inference logs are saved to `Deployment/inference_log.csv`.
- The app displays the last inferences and offers a CSV download.

## Demo Video

[![Watch the demo](https://img.youtube.com/vi/D7286R2i-ok/hqdefault.jpg)](https://youtu.be/D7286R2i-ok)

## Model Artifacts

Expected files under `Deployment/saved_model/`:
- `lstm_model.h5` – trained TensorFlow/Keras model
- `tokenizer.pkl` – fitted `Tokenizer`
- `label_encoder.pkl` – fitted `LabelEncoder`
- `model_metadata.pkl` (optional) – dict with `max_length`

If `model_metadata.pkl` is missing, `max_length=100` is used for padding.
