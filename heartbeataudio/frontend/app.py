from flask import *

import tensorflow as tf
import numpy as np
import librosa
import os
from werkzeug.utils import secure_filename
import os
import sqlite3
from keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import json
import joblib
from sklearn.preprocessing import StandardScaler


import librosa.display
import matplotlib.pyplot as plt

import google.generativeai as genai
import os

# ===== LOAD NEW HEART MODEL + SCALER + ENCODER =====
heart_model = tf.keras.models.load_model("heart_sound_bilstm_bigru_model.h5")
scaler = joblib.load("heart_scaler.pkl")
label_encoder = joblib.load("heart_label_encoder.pkl")


genai.configure(api_key="Key")
model = genai.GenerativeModel("gemini-2.5-flash")

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
@app.route('/')
def home():
    return render_template('home.html')


@app.route('/logon')
def logon():
    return render_template('signup.html')


@app.route('/login')
def login():
    return render_template('signin.html')


@app.route("/signup")
def signup():

    username = request.args.get('user', '')
    name = request.args.get('name', '')
    email = request.args.get('email', '')
    number = request.args.get('mobile', '')
    password = request.args.get('password', '')
    con = sqlite3.connect('signup.db')
    cur = con.cursor()
    cur.execute("insert into `info` (`user`,`email`, `password`,`mobile`,`name`) VALUES (?, ?, ?, ?, ?)",
                (username, email, password, number, name))
    con.commit()
    con.close()
    return render_template("signin.html")


@app.route("/signin")
def signin():

    mail1 = request.args.get('user', '')
    password1 = request.args.get('password', '')
    con = sqlite3.connect('signup.db')
    cur = con.cursor()
    cur.execute(
        "select `user`, `password` from info where `user` = ? AND `password` = ?", (mail1, password1,))
    data = cur.fetchone()

    if data == None:
        return render_template("signin.html")

    elif mail1 == 'admin' and password1 == 'admin':
        return redirect("/index")

    elif mail1 == str(data[0]) and password1 == str(data[1]):
        return redirect("/index")
    else:
        return render_template("signup.html")


@app.route('/index')
def index():
    return render_template('index.html', title='This is an RNN based network to predict whether cancer exists')


@app.route('/upload2', methods=['GET'])
def upload_images():
    return render_template("upload.html")


@app.route('/upload2multiple', methods=['GET'])
def upload_imagesmultiple():
    return render_template("uploadmultiple.html")


@app.route('/getImg/', methods=['GET', 'POST'])
def getImg():
    imgData = request.files["image"]
    path = "static/upload/"
    imgName = imgData.filename
    file_path = path + imgName
    imgData.save(file_path)
    url = file_path
    return render_template("upload_ok.html", url=url)

from tensorflow.keras.layers import LSTM
from tensorflow.keras.models import load_model

class FixedLSTM(LSTM):
    def __init__(self, *args, **kwargs):
        kwargs.pop("time_major", None)
        super().__init__(*args, **kwargs)

# def load_model_lstm():
#     model = load_model(
#         "final.hdf5",
#         custom_objects={"LSTM": FixedLSTM},
#         compile=False
#     )
#     return model

# def load_model_lstm():
#     model = tf.keras.models.load_model('final.hdf5')
#     return model

def load_heart_model():
    model = tf.keras.models.load_model("heart_sound_bilstm_bigru_model.h5")
    return model




# def heart_prediction(file_path, duration=10, sr=22050):
    
#     import librosa
#     import numpy as np
#     import matplotlib.pyplot as plt
#     import matplotlib
#     model = load_model_lstm()
#     matplotlib.use('Agg') 
#     # Load full audio
#     y, sr = librosa.load(file_path, sr=sr)

#     # ================== SPECTROGRAM IMAGE (SAFE MODE) ==================
#     spectrogram = librosa.feature.melspectrogram(y=y, sr=sr)
#     spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)

#     plt.figure(figsize=(10, 4))
#     plt.imshow(spectrogram_db, aspect='auto', origin='lower')
#     plt.colorbar(format='%+2.0f dB')
#     plt.title('Mel Spectrogram')
#     plt.xlabel('Time Frames')
#     plt.ylabel('Mel Bands')
#     plt.tight_layout()
#     plt.savefig("static/spectrogram.png")
#     plt.close()


#     # ================== MFCC IMAGE (SAFE MODE) ==================
#     mfcc_img = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

#     plt.figure(figsize=(10, 4))
#     plt.imshow(mfcc_img, aspect='auto', origin='lower')
#     plt.colorbar()
#     plt.title('MFCC')
#     plt.xlabel('Time Frames')
#     plt.ylabel('MFCC Coefficients')
#     plt.tight_layout()
#     plt.savefig("static/mfcc.png")
#     plt.close()


#     # ================== PREDICTION ==================
#     classes = ["artifact", "murmur", "normal"]
#     input_length = sr * duration

#     # Load fixed-length audio for model
#     X, sr = librosa.load(file_path, sr=sr, duration=duration)
#     dur = librosa.get_duration(y=X, sr=sr)

#     # Pad audio if shorter
#     if round(dur) < duration:
#         X = librosa.util.fix_length(X, size=input_length)

#     # Extract MFCC features for model
#     mfcc_feat = np.mean(
#         librosa.feature.mfcc(y=X, sr=sr, n_mfcc=52, n_fft=512, hop_length=2048).T,
#         axis=0
#     )

#     mfcc_feat = mfcc_feat.reshape(1, 52, 1)

#     # Predict
#     preds = model.predict(mfcc_feat)
#     preds = classes[np.argmax(preds)]

#     return preds

def heart_prediction(file_path):
    try:
        import matplotlib
        matplotlib.use('Agg')

        # ===== LOAD AUDIO =====
        y, sr = librosa.load(file_path, sr=22050, duration=5)

        # ===== SPECTROGRAM IMAGE =====
        spectrogram = librosa.feature.melspectrogram(y=y, sr=sr)
        spectrogram_db = librosa.power_to_db(spectrogram, ref=np.max)

        plt.figure(figsize=(10, 4))
        plt.imshow(spectrogram_db, aspect='auto', origin='lower')
        plt.colorbar(format='%+2.0f dB')
        plt.title('Mel Spectrogram')
        plt.tight_layout()
        plt.savefig("static/spectrogram.png")
        plt.close()

        # ===== MFCC IMAGE =====
        mfcc_img = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=52)

        plt.figure(figsize=(10, 4))
        plt.imshow(mfcc_img, aspect='auto', origin='lower')
        plt.colorbar()
        plt.title('MFCC')
        plt.tight_layout()
        plt.savefig("static/mfcc.png")
        plt.close()

        # ===== FEATURE EXTRACTION =====
        mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=52).T, axis=0)
        feature = mfccs.reshape(1, -1)

        # ===== SCALE =====
        feature_scaled = scaler.transform(feature)

        # ===== RESHAPE FOR MODEL =====
        feature_reshaped = feature_scaled.reshape(1, 1, feature_scaled.shape[1])

        # ===== PREDICT =====
        prediction = heart_model.predict(feature_reshaped)
        pred_idx = np.argmax(prediction)

        result = label_encoder.inverse_transform([pred_idx])[0]

        return result

    except Exception as e:
        print("Heart prediction error:", e)
        return "error"


@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    url = request.args.get('url')
    path = url

    # Get file label if needed
    x = path.split(r"/")[-1].split("__")[0]

    # Get model prediction
    result = heart_prediction(path)

    # ---------------- MEDICAL REPORT MAPPING ----------------
    # report = {}

    # if result == "artifact":
    #     report = {
    #         "meaning": "The audio recording contains noise or distortion.",
    #         "disease": "Not a disease (Recording Artifact / Noise)",
    #         "symptoms": "No medical symptoms. This is a technical recording issue.",
    #         "suggestion": "Re-record the heartbeat sound in a quiet environment with proper sensor placement."
    #     }

    # elif result == "murmur":
    #     report = {
    #         "meaning": "Abnormal turbulent blood flow detected in the heart.",
    #         "disease": "Valvular Heart Disease, Congenital Defects, Cardiomyopathy",
    #         "symptoms": "Chest pain, shortness of breath, fatigue, palpitations, dizziness",
    #         "suggestion": "Consult a cardiologist immediately. Perform ECG, 2D Echo, and Doppler tests. Avoid heavy physical activity."
    #     }

    # elif result == "normal":
    #     report = {
    #         "meaning": "Normal and healthy heart sound detected.",
    #         "disease": "No heart disease detected",
    #         "symptoms": "No abnormal symptoms observed",
    #         "suggestion": "Maintain a healthy lifestyle. Regular exercise and routine cardiac checkups are recommended."
    #     }

    report = {}

    if result == "normal":
        report = {
            "meaning": "Normal heart sound detected",
            "disease": "No heart disease",
            "symptoms": "No abnormal symptoms",
            "suggestion": "Heart sounds are healthy"
        }

    elif result == "murmur":
        report = {
            "meaning": "Heart murmur detected",
            "disease": "Possible valve disorder",
            "symptoms": "Chest pain, fatigue, shortness of breath",
            "suggestion": "Consult cardiologist and take Echo test"
        }

    elif result == "extrastole":
        report = {
            "meaning": "Extra heartbeat detected",
            "disease": "Arrhythmia possibility",
            "symptoms": "Palpitations, skipped beats",
            "suggestion": "ECG monitoring recommended"
        }

    elif result == "extrahls":
        report = {
            "meaning": "Extra heart sound detected",
            "disease": "Possible cardiac dysfunction",
            "symptoms": "Irregular heart rhythm",
            "suggestion": "Medical evaluation needed"
        }

    elif result == "artifact":
        report = {
            "meaning": "Noise in recording",
            "disease": "Not a disease",
            "symptoms": "No symptoms",
            "suggestion": "Record again in quiet place"
        }


    return render_template(
        'prediction.html',
        pred=str(result),
        data=x,
        url=url,
        report=report
    )


@app.route("/resp")
def resp():
    return render_template("resp.html")


@app.route("/checkpredict", methods=["POST"])
def checkpredict():
    model = load_model("fcn.h5")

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

    # Format probabilities
    probs = {cls: float(p) for cls, p in zip(le.classes_, pred[0])}

    # ---------------- MEDICAL REPORT MAPPING ----------------
    report = {}

    if predicted_label == "Healthy":
        report = {
            "meaning": "Normal and healthy lung sound detected.",
            "disease": "No respiratory disease detected",
            "symptoms": "No abnormal respiratory symptoms observed",
            "suggestion": "Maintain a healthy lifestyle. Avoid smoking, exercise regularly, and go for routine health checkups."
        }

    elif predicted_label == "COPD":
        report = {
            "meaning": "Chronic obstruction detected in airflow of lungs.",
            "disease": "Chronic Obstructive Pulmonary Disease (COPD)",
            "symptoms": "Chronic cough, breathlessness, wheezing, chest tightness, fatigue",
            "suggestion": "Consult a pulmonologist. Stop smoking immediately. Use prescribed inhalers and perform breathing exercises regularly."
        }

    elif predicted_label == "Pneumonia":
        report = {
            "meaning": "Abnormal lung sound indicating lung infection.",
            "disease": "Pneumonia (lung infection)",
            "symptoms": "Fever, cough with mucus, chest pain, difficulty breathing, chills",
            "suggestion": "Seek immediate medical care. Antibiotics or antivirals may be required. Adequate rest and hydration are essential."
        }

    elif predicted_label == "URTI":
        report = {
            "meaning": "Upper respiratory tract infection detected.",
            "disease": "Upper Respiratory Tract Infection (Common Cold, Sinusitis, Pharyngitis)",
            "symptoms": "Runny nose, sore throat, sneezing, cough, mild fever",
            "suggestion": "Take rest, drink warm fluids, use steam inhalation. Consult a doctor if symptoms persist more than 3 days."
        }

    elif predicted_label == "Bronchiectasis":
        report = {
            "meaning": "Permanent widening of airways detected in lung sound pattern.",
            "disease": "Bronchiectasis",
            "symptoms": "Chronic cough, thick mucus, breathlessness, recurrent chest infections",
            "suggestion": "Consult a pulmonologist. Chest physiotherapy, antibiotics, and airway clearance therapy are recommended."
        }

    elif predicted_label == "Bronchiolitis":
        report = {
            "meaning": "Inflammation detected in the small airways of lungs.",
            "disease": "Bronchiolitis",
            "symptoms": "Wheezing, rapid breathing, cough, difficulty feeding (in infants), fever",
            "suggestion": "Consult a doctor immediately, especially for infants. Oxygen therapy and supportive care may be required."
        }

    return render_template(
        "resp.html",
        filename=file.filename,
        result=predicted_label,
        probabilities=probs,
        report=report
    )

@app.route("/chat", methods=["POST"])
def chat():
    # genai.configure(api_key="AIzaSyBYXwuhSK6u8A_rcKGT3ATWU0Zr2W4EpHY")
    # model = genai.GenerativeModel("gemini-2.5-flash")
    data = request.get_json()
    user_message = data.get("message")
    print(data,user_message)


    if not user_message:
         return jsonify({"reply": "Please enter a message."})


    try:
        response = model.generate_content(
        f"You are a medical assistant chatbot for heart and lung disease diagnosis. Answer clearly and safely.\nUser: {user_message}"
        )


        return jsonify({"reply": response.text})


    except Exception as e:
             print(e)
             return jsonify({"reply": "Error connecting to AI model."})
@app.route("/chatpage")
def chatpage():
    return render_template("chat.html")
if __name__ == "__main__":
    app.run(host='127.0.0.1', port=5000, debug=True)
