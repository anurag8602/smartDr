from fastapi import FastAPI

from app.api.v1.router import api_router

app = FastAPI(title="SMART-DR API", version="0.1.0")
app.include_router(api_router, prefix="/api/v1")


@app.get("/", tags=["root"])
async def root() -> dict[str, str]:
    return {"message": "SMART-DR API is running"}
