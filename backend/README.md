# SMART-DR Backend

FastAPI service for the SMART-DR application.

## Local development

1. Create and activate a Python virtual environment.
2. Install dependencies: `pip install -r requirements.txt`.
3. Start the development server from this directory: `uvicorn app.main:app --reload`.
4. Open `http://127.0.0.1:8000/docs` for the interactive API docs.

Health check: `GET /api/v1/health`.
