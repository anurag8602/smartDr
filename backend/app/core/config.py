import os
from pathlib import Path

from dotenv import load_dotenv

# Loads backend/.env for local development. Variables already set by the
# deployment platform take priority, and a missing .env file is ignored.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

MODEL_BASE_API = os.environ.get("MODEL_BASE_API")
MODEL_API_KEY = os.environ.get("MODEL_API_KEY")
MODEL_NAME = os.environ.get("MODEL_NAME", "openrouter/free")

missing = [name for name in ("MODEL_BASE_API", "MODEL_API_KEY") if not os.environ.get(name)]
if missing:
    raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")
