# Backend (FastAPI)
## Quick start (Linux/Mac)
1. cd backend
2. python -m venv venv
3. source venv/bin/activate
4. pip install -r requirements.txt
5. uvicorn main:app --reload --port 8000

Example:
curl -F "file=@example_data.csv" -F "range=24h" http://127.0.0.1:8000/predict
