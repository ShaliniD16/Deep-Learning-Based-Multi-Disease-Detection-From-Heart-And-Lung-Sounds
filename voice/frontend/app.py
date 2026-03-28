import os
import numpy as np
import librosa
from flask import Flask, request, render_template, redirect, url_for
from keras.models import load_model
from sklearn.preprocessing import LabelEncoder

# ------------------------------
# Flask App Setup
# ------------------------------
app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ------------------------------
# Load trained model
# ------------------------------
model = load_model("../working/fcn.h5")

# ------------------------------
# Label Encoder
# ------------------------------
classes = ['Bronchiectasis', 'Bronchiolitis', 'COPD', 'Healthy', 'Pneumonia', 'URTI']
le = LabelEncoder()
le.fit(classes)

# ------------------------------
# Feature Extraction
# ------------------------------
def extract_features(audio_path):
    y, sr = librosa.load(audio_path, sr=22050)
    mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=24).T, axis=0)
    chromagrams = np.mean(librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=24).T, axis=0)
    mel_specs = np.mean(librosa.feature.melspectrogram(y=y, sr=sr).T, axis=0)
    spec_contrasts = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6).T, axis=0)
    tonal_centroids = np.mean(librosa.feature.tonnetz(y=y, sr=sr).T, axis=0)
    features = np.concatenate([mfccs, chromagrams, mel_specs, spec_contrasts, tonal_centroids], axis=0)
    return features

# ------------------------------
# Routes
# ------------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return render_template("index.html", error="No file part")

    file = request.files["file"]
    if file.filename == "":
        return render_template("index.html", error="No file selected")

    # Save uploaded file
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    # Extract features
    X_single = extract_features(filepath)
    X_single = np.reshape(X_single, (1, 189, 1))  # match model input shape

    # Predict
    pred = model.predict(X_single)
    predicted_class_index = np.argmax(pred)
    predicted_label = le.inverse_transform([predicted_class_index])[0]

    # Format probabilities for display
    probs = {cls: float(p) for cls, p in zip(le.classes_, pred[0])}

    return render_template(
        "index.html",
        filename=file.filename,
        result=predicted_label,
        probabilities=probs
    )

# ------------------------------
# Run the Flask app
# ------------------------------
if __name__ == "__main__":
    app.run()
