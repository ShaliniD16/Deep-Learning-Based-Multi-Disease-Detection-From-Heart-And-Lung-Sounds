import tensorflow as tf
import numpy as np
import librosa
import os
def load_model_lstm():
  model = tf.keras.models.load_model('RNN_LSTM_final.hdf5')
  return model
def heart_prediction (file_path, duration=10, sr=22050):
    model = load_model_lstm()
    classes=["artifact","murmur","normal"]
    input_length=sr*duration
    
    X, sr = librosa.load(file_path, sr=sr, duration=duration) 
    dur = librosa.get_duration(y=X, sr=sr)
    
    # pad audio file same duration
    if (round(dur) < duration):
        X = librosa.util.fix_length(X, size=input_length)
        
    mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sr, n_mfcc=52, n_fft=512,hop_length=2048).T,axis=0)
    feature = np.array(mfccs).reshape([-1,1])
    
    preds=model.predict(mfccs.reshape(1,52,1))
    preds=classes [np.argmax(preds)]
    return preds

print(heart_prediction(r"F:\projects\latest\new\Heartbeat\dataset\Heartbeat_Sound\extrahls\extrahls__201101160804.wav"))
