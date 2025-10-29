from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
import pandas as pd
import io
from utils import load_csv
from model import train_or_load, forecast
from sklearn.metrics import mean_absolute_error, mean_squared_error

app = FastAPI(title="SmartEnergy Forecast API")

@app.post("/upload")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    contents = await file.read()
    try:
        df = load_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    sample = df.head(20).to_dict(orient='records')
    stats = {"start": str(df['timestamp'].min()), "end": str(df['timestamp'].max()), "count": len(df)}
    return {"preview": sample, "stats": stats}

@app.post("/predict")
async def predict(file: UploadFile = File(...), range: str = Form("24h"), retrain: bool = Form(False)):
    contents = await file.read()
    try:
        df = load_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    seq_len = 24
    model, scaler, seq_len = train_or_load(df, seq_len=seq_len, retrain=retrain)
    horizon = 24 if range in ["24h","24"] else 7
    recent_vals = df['value'].values[-seq_len:]
    preds = forecast(model, scaler, recent_vals, horizon=horizon, seq_len=seq_len)
    last_ts = df['timestamp'].iloc[-1]
    mean_diff = df['timestamp'].diff().dropna().dt.total_seconds().mean()
    if mean_diff <= 3600:
        periods = pd.date_range(start=last_ts + pd.Timedelta(hours=1), periods=horizon, freq='H')
    else:
        periods = pd.date_range(start=last_ts + pd.Timedelta(days=1), periods=horizon, freq='D')
    pred_df = pd.DataFrame({ "timestamp": periods, "predicted": preds })
    metrics = {"mae": None, "rmse": None}
    try:
        N = min(len(preds), len(df)//4)
        if N >= 5:
            back_preds = []
            for i in range(N):
                window = df['value'].values[i: i + seq_len]
                p = forecast(model, scaler, window, horizon=1, seq_len=seq_len)
                back_preds.append(p[0])
            actual = df['value'].values[seq_len:seq_len+len(back_preds)]
            metrics['mae'] = float(mean_absolute_error(actual, back_preds))
            metrics['rmse'] = float(mean_squared_error(actual, back_preds, squared=False))
    except Exception:
        pass
    response = {
        "predictions": pred_df.to_dict(orient='records'),
        "metrics": metrics,
        "avg_predicted_usage": float(pred_df['predicted'].mean()),
        "peak_hour": str(pred_df.loc[pred_df['predicted'].idxmax(), 'timestamp'])
    }
    return JSONResponse(content=response)

