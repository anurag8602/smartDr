import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.router import api_router

logger = logging.getLogger(__name__)

app = FastAPI(title="SMART-DR API", version="0.1.0")
app.include_router(api_router, prefix="/api")


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, error: Exception) -> JSONResponse:
    """Log unexpected errors and return a safe message without internal details."""
    logger.error("%s %s failed", request.method, request.url.path, exc_info=error)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/", tags=["root"])
async def root() -> dict[str, str]:
    return {"message": "SMART-DR API is running"}
