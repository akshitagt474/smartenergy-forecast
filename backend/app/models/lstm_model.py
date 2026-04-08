import os
import numpy as np
import joblib
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.losses import Huber
loss = Huber()

MODEL_PATH  = "saved_models/energy_lstm.keras"
SCALER_PATH = "saved_models/scaler.save"


def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len])
        y.append(data[i + seq_len])
    return np.array(X), np.array(y)


def build_model(input_shape):
    model = Sequential([
        LSTM(64, input_shape=input_shape, return_sequences=True),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(16, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train_or_load(df, seq_len=48, retrain=False):
    os.makedirs("saved_models", exist_ok=True)

    if not retrain and os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        # BUG FIX: wrap load in try/except — a corrupt or incompatible saved
        # model (e.g. from a previous TF version) would crash with an opaque
        # error. Now we fall through to a clean retrain instead.
        try:
            model  = load_model(MODEL_PATH, compile=False)
            scaler = joblib.load(SCALER_PATH)
            return model, scaler
        except Exception as e:
            print(f"[lstm_model] Could not load saved model ({e}). Retraining from scratch.")

    values = df["value"].values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(values)

    X, y = create_sequences(scaled_data, seq_len)

    model = build_model((seq_len, 1))
    model.fit(
        X, y,
        epochs=15,
        batch_size=32,
        validation_split=0.1,
        verbose=0,
    )

    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    return model, scaler


def forecast(model, scaler, last_window, horizon, seq_len):
    """Recursive multi-step forecasting. last_window must be raw (unscaled) values."""
    current_batch = scaler.transform(last_window.reshape(-1, 1)).reshape(1, seq_len, 1)
    predictions   = []

    for _ in range(horizon):
        pred = model.predict(current_batch, verbose=0)[0]
        predictions.append(pred)
        current_batch = np.append(current_batch[:, 1:, :], pred.reshape(1, 1, 1), axis=1)

    return scaler.inverse_transform(np.array(predictions)).flatten()