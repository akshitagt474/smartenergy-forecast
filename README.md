# SmartEnergy Forecast (Ready-made)
This package contains a ready-made project for the SmartEnergy Forecast app.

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
