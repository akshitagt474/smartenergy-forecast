import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from app.models.lstm_model import train_or_load, create_sequences, forecast

# Single source of truth for sequence length — must match lstm_model default
SEQ_LEN = 24


def predict_energy(df, horizon=24, retrain=False):
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input is not a DataFrame")

    if "value" not in df.columns:
        raise ValueError(f"Expected 'value' column. Found: {list(df.columns)}")

    model, scaler = train_or_load(df, seq_len=SEQ_LEN, retrain=retrain)

    values      = df["value"].to_numpy().reshape(-1, 1)
    scaled_data = scaler.transform(values)

    # ── Train / Test split for evaluation ────────────────────────────────────
    X, y = create_sequences(scaled_data, SEQ_LEN)

    if len(X) == 0:
        raise ValueError("Not enough data to create sequences (need at least seq_len + 1 rows)")

    split  = int(len(X) * 0.8)
    X_test = X[split:]
    y_test = y[split:]

    if len(X_test) == 0:
        raise ValueError("Not enough data for a test split")

    # ── Evaluation metrics ────────────────────────────────────────────────────
    preds_scaled  = model.predict(X_test, verbose=0)
    preds_actual  = scaler.inverse_transform(preds_scaled).flatten()
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    rmse = float(np.sqrt(mean_squared_error(y_test_actual, preds_actual)))
    mae  = float(mean_absolute_error(y_test_actual, preds_actual))

    eval_slice = min(200, len(y_test_actual))
    evaluation = [
        {
            "index":     int(i),
            "actual":    round(float(y_test_actual[i]), 4),
            "predicted": round(float(preds_actual[i]),  4),
        }
        for i in range(eval_slice)
    ]

    # ── Future forecast ───────────────────────────────────────────────────────
    last_window  = df["value"].to_numpy()[-SEQ_LEN:]
    future_preds = forecast(model, scaler, last_window, horizon=horizon, seq_len=SEQ_LEN)

    last_ts   = df["timestamp"].iloc[-1]
    future_ts = pd.date_range(
        start=last_ts + pd.Timedelta(hours=1),
        periods=horizon,
        freq="h",
    )

    future = [
        {"timestamp": str(ts), "kWh": round(float(v), 4)}
        for ts, v in zip(future_ts, future_preds)
    ]

    return {
        "forecast":   future,
        "evaluation": evaluation,
        "rmse":       round(rmse, 4),
        "mae":        round(mae,  4),
    }