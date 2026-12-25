import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB

model = load_model("emotion_model.keras")
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if file is None:
        return jsonify(error="Image nahi mili"), 400
    data = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        return jsonify(error="Ye valid image nahi hai"), 400

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = []
    for (x, y, w, h) in detector.detectMultiScale(gray, 1.2, 5, minSize=(48, 48)):
        face = cv2.resize(gray[y:y+h, x:x+w], (48, 48))
        probs = model.predict(face.reshape(1, 48, 48, 1), verbose=0)[0]
        best = int(probs.argmax())
        faces.append({
            "box": [int(x), int(y), int(w), int(h)],
            "emotion": EMOTIONS[best],
            "confidence": round(float(probs[best]) * 100, 1),
            "all": {e: round(float(p) * 100, 1) for e, p in zip(EMOTIONS, probs)}})
    return jsonify(faces=faces)

if __name__ == "__main__":
    app.run(debug=False)
