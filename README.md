# Week 2 — Image Captioning + Toxic Text Classification

This week delivers an end-to-end pipeline that:

- Generates captions for uploaded images using BLIP.
- Classifies the generated captions (and any user-entered text) with a saved LSTM model.
- Exposes both via a Streamlit UI and logs all inferences to a CSV “database”.

## Repository Structure

- [Deployment/](Deployment/) — runnable code for inference and a Streamlit app
  - [app.py](Deployment/app.py) — Streamlit UI for image→caption→classify and direct text classification
  - [main.py](Deployment/main.py) — text-only CLI for classification (kept for convenience)
  - [image_caption.py](Deployment/image_caption.py) — BLIP image captioning + image classification helper
  - [text_classifier.py](Deployment/text_classifier.py) — standalone text preprocessing + LSTM classifier
  - [requirements.txt](Deployment/requirements.txt) — Python dependencies
  - [saved_model/](Deployment/saved_model/) — model artifacts (`lstm_model.h5`, `tokenizer.pkl`, `label_encoder.pkl`, `model_metadata.pkl`)
- Research_part/ — notebooks and experiments (if any)

## Setup

Windows PowerShell example:

```powershell
cd e:\D\Cellula\NLP\Week2
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r Deployment/requirements.txt
```

Notes:
- First run will fetch small NLTK resources (`punkt`, `stopwords`).
- The caption model (BLIP) is downloaded from Hugging Face on first use and can take a few minutes.
- If you have a CUDA GPU, PyTorch will use it automatically when available.

## Run — Streamlit App

Launch the web UI to upload images, generate captions, classify text, and log results:

```powershell
streamlit run Deployment/app.py
```

What you can do in the app:
- Upload one or more images → get captions and toxicity predictions.
- Enter custom text for direct classification.
- View recent results and download the CSV log.

CSV log location: [Deployment/inference_log.csv](Deployment/inference_log.csv) (auto-created; ignored by Git).

## Run — CLI (Text Only)

Interactive mode:

```powershell
python Deployment/main.py
```

One-liner:

```powershell
python Deployment/main.py "You are amazing and kind!"
```

## Model Artifacts

Place the following under [Deployment/saved_model/](Deployment/saved_model/):
- `lstm_model.h5` — trained Keras LSTM
- `tokenizer.pkl` — fitted Keras Tokenizer
- `label_encoder.pkl` — fitted LabelEncoder
- `model_metadata.pkl` — dictionary (e.g., `{ "max_length": 100 }`)

If `model_metadata.pkl` is missing, `max_length=100` is used.

## Demo Video

See the app in action:

[![Watch the demo](https://img.youtube.com/vi/D7286R2i-ok/hqdefault.jpg)](https://youtu.be/D7286R2i-ok)

## Troubleshooting

- “Import … could not be resolved”: ensure your VS Code interpreter matches the virtual env where you installed requirements.
- Slow first run: BLIP weights download on demand; subsequent runs are faster.
- NLTK LookupError: the app attempts to download missing tokenizers/stopwords automatically; if offline, pre-download them.

## Quick Reference (Key Files)

- Captioning: [Deployment/image_caption.py](Deployment/image_caption.py)
- Text preprocessing + classify: [Deployment/text_classifier.py](Deployment/text_classifier.py)
- Streamlit UI: [Deployment/app.py](Deployment/app.py)
- Requirements: [Deployment/requirements.txt](Deployment/requirements.txt)