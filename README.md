# SmartEnergy Forecast 
SmartEnergy Forecast is an AI-powered web application that predicts future household energy consumption using deep learning (LSTM).
Users can upload their historical energy usage data (CSV format), and the system forecasts hourly or daily energy demand for the next few days — helping optimize power usage and improve energy efficiency.

## Features
Upload CSV data: Accepts time-series energy usage files with timestamps and kWh readings.

AI Forecasting Model: LSTM-based model trained on user data to predict upcoming consumption trends.

Interactive Visualization: Compares past and predicted energy consumption on a dynamic chart.

Flexible Forecast Range: Predict the next 24 hours or the next 7 days.

Performance Metrics: Displays MAE, RMSE, and average predicted usage.

Download Results: Export forecasted data as a CSV file.

Clean UI: Built with React + TailwindCSS for a modern dashboard experience.

Backend: FastAPI + TensorFlow + Pandas handle the ML pipeline and API endpoints.

## Contents
- backend/: FastAPI backend with LSTM model training/prediction + example CSV
- frontend/: lightweight HTML+JS demo that uploads CSV and shows chart

## Quick start
1. Start backend:
   - cd backend
   - python -m venv venv
   - source venv/bin/activate    (or venv\Scripts\activate on Windows)
   - pip install -r requirements.txt
   - uvicorn main:app --reload --port 8000
2. Open frontend/index.html in your browser and upload backend/example_data.csv

## Notes
- The backend includes a simple LSTM training routine. The first prediction call may take time as it may train the model.
- This repo is intended to help beginners get started quickly.
