# ⚡ Energy Consumption Forecasting Dashboard (LSTM)

An interactive machine learning dashboard for forecasting energy consumption using LSTM (Long Short-Term Memory) neural networks. This project demonstrates end-to-end time-series modeling with a local frontend-backend setup.

---

## Features

* Time-series forecasting using LSTM
* Multi-step prediction (next 24 hours)
* Model evaluation (MAE, RMSE)
* Upload custom CSV datasets
* Optional model retraining
* Interactive dashboard (runs locally)

---

## Model Details

* Model: LSTM (TensorFlow/Keras)
* Architecture:

  * LSTM (64 units)
  * Dropout (0.2)
  * LSTM (32 units)
  * Dense layers
* Loss Function: Mean Squared Error (MSE)
* Input: Sliding window sequences
* Output: Next timestep prediction
* Forecasting: Recursive multi-step inference

---

## Performance

* MAE: ~1.5
* RMSE: ~2.1

The model captures overall consumption trends effectively but tends to smooth out sharp spikes.

---

## Tech Stack

### Backend

* FastAPI
* TensorFlow / Keras
* NumPy, Pandas
* Scikit-learn

### Frontend

* React.js
* Chart.js / Recharts

---

## How It Works

1. Upload a CSV dataset containing time-series energy consumption
2. Data is scaled and converted into sequences
3. LSTM model is trained or loaded
4. Forecast is generated recursively
5. Predictions and evaluation metrics are displayed in the dashboard

---

## ▶️ Running Locally

### Backend

```bash id="a1b2c3"
cd backend
uvicorn main:app --reload
```

### Frontend

```bash id="d4e5f6"
cd frontend
npm install
npm start
```

---

## Project Structure

```id="g7h8i9"
├── backend/
│   ├── lstm_model.py
│   ├── main.py
│   └── saved_models/
├── frontend/
│   └── src/
├── data/
├── README.md
```

---

## Limitations

* Struggles with sharp spikes in consumption
* Recursive forecasting accumulates error over time
* Limited feature engineering (uses primarily past values)

---

## Future Improvements

* Add lag-based and time-based features
* Improve spike prediction
* Experiment with XGBoost / hybrid models
* Deploy using Docker or cloud platforms

---

## Author

**Akshita Guha Thakurta**

---

## ⭐ Key Learnings

* Time-series forecasting using LSTM
* Sequence generation and scaling
* Multi-step recursive prediction
* Building ML-backed interactive dashboards
* Integrating FastAPI with React

---
