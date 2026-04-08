from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io
from app.utils import load_csv
from app.services.forecaster import predict_energy
import traceback

app = FastAPI(title="SmartEnergy Pro API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
    "http://localhost:3000",
    "http://127.0.0.1:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict")
async def predict(
    file: UploadFile = File(...), 
    range_type: str = Form("24h"), 
    retrain: bool = Form(False)
):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="File must be a CSV")
    
    contents = await file.read()
    try:
        df = load_csv(io.BytesIO(contents))
        horizon = 24 if range_type == "24h" else 168
        
        # Call the service layer
        result = predict_energy(df, horizon=horizon, retrain=retrain)
        return result
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))