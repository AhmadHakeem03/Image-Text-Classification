# Image & Text Classification Streamlit App

This Streamlit application provides an interactive interface for classifying text or images into one of 9 categories using an LSTM neural network model.

## Features

- **📝 Text Classification**: Directly input text and classify it
- **🖼️ Image Classification**: Upload an image, automatically generate a caption using BLIP model, and classify the caption
- **📊 Confidence Scores**: View the confidence level for predictions
- **📈 Probability Distribution**: See the prediction probabilities for all 9 classes
- **🎨 Interactive UI**: User-friendly Streamlit interface with tabs and visualizations

## Project Structure

```
Deployment_testing/
├── streamlit_app.py           # Main Streamlit application
├── image_caption.py           # BLIP image captioning module
├── app.py                     # Original app file
├── requirements.txt           # Python dependencies
├── README.md                  # This file
└── LSTM_model/
    ├── lstm_model.h5          # Trained LSTM model
    ├── tokenizer.pkl          # Text tokenizer
    ├── label_encoder.pkl      # Class label encoder
    └── model_metadata.pkl     # Model metadata
```

## Installation

1. Install Python 3.8+

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Running the App

1. Navigate to the project directory:
```bash
cd Deployment_testing
```

2. Run the Streamlit app:
```bash
streamlit run streamlit_app.py
```

3. The app will open in your browser (typically at `http://localhost:8501`)

## How to Use

### Text Classification Tab
1. Enter or paste text in the text area
2. Click "🔍 Classify Text" button
3. View the predicted class and confidence score
4. See probability distribution across all 9 classes

### Image Classification Tab
1. Upload an image (JPG, PNG, GIF, BMP)
2. Click "🔍 Classify Image" button
3. The app will:
   - Generate a caption from the image using BLIP model
   - Classify the caption using the LSTM model
4. View results with confidence score and class probabilities

## Model Details

- **LSTM Model**: Trained on 9 classes for text classification
- **Input**: Text sequences up to max_seq_length tokens
- **Output**: Class predictions with confidence scores
- **Image Processing**: BLIP model converts images to captions for classification

## Requirements

- Python 3.8+
- TensorFlow/Keras for LSTM model
- Transformers for BLIP image captioning
- PyTorch for model inference
- Streamlit for web interface
- Pillow for image processing

## Notes

- The first run will download the BLIP model (~1.5GB) from Hugging Face
- GPU is recommended for faster inference, but CPU works too
- Image classification is slower than text classification due to caption generation
