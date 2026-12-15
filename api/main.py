"""FastAPI service.  Run with:  uvicorn api.main:app --reload"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Satellite Wildfire Detection", version="0.1.0")


class PredictRequest(BaseModel):
    bbox: list[float] = Field(..., min_length=4, max_length=4,
                              description="west, south, east, north (EPSG:4326)")
    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    # TODO: fetch scene for bbox/date -> patches -> U-Net -> polygonize -> GeoJSON
    raise HTTPException(status_code=501, detail="Model not trained yet.")
