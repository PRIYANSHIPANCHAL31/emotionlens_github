# EmotionLens: AI Emotion Recognition

Detects faces and classifies 7 expressions from photos or live webcam, with confidence scores, session analysis and CSV export.

## Two parts
- `index.html`: live web demo. JavaScript + pretrained face-api.js models (TinyFaceDetector, FaceExpressionNet). Runs fully in the browser.
- `python/`: Flask + OpenCV + TensorFlow/Keras version with a CNN training script for FER-2013.

## Run the Python version
    cd python
    pip install -r requirements.txt
    # put FER-2013 in data/train and data/test
    python train_model.py
    python app.py

## Limitations
Low light and side faces reduce accuracy. An expression is not proof of a feeling.
