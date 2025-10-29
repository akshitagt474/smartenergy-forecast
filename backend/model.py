import os
import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
import joblib

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "lstm_model.h5")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.save")

def build_model(input_shape):
    model = Sequential([
        LSTM(32, input_shape=input_shape, return_sequences=False),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def train_or_load(df, seq_len=24, epochs=10, retrain=False):
    os.makedirs(MODEL_DIR, exist_ok=True)
    values = df['value'].values.reshape(-1,1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)
    X, y = [], []
    for i in range(len(scaled)-seq_len):
        X.append(scaled[i:i+seq_len])
        y.append(scaled[i+seq_len])
    X = np.array(X)
    y = np.array(y)
    if not retrain and os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        model = load_model(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler, seq_len
    model = build_model((seq_len, 1))
    es = EarlyStopping(patience=3, restore_best_weights=True)
    model.fit(X, y, epochs=epochs, batch_size=32, validation_split=0.1, callbacks=[es], verbose=1)
    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    return model, scaler, seq_len

def forecast(model, scaler, recent_values, horizon=24, seq_len=24):
    inv = []
    seq = scaler.transform(recent_values.reshape(-1,1))[-seq_len:].reshape(1, seq_len, 1)
    for _ in range(horizon):
        pred = model.predict(seq, verbose=0)[0,0]
        inv.append(pred)
        seq = np.append(seq[:,1:,:], [[[pred]]], axis=1)
    inv = scaler.inverse_transform(np.array(inv).reshape(-1,1)).flatten()
    return inv
