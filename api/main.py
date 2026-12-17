"""FastAPI service: Sentinel-2 burned-area detection as GeoJSON.

    uvicorn api.main:app --reload

Settings (environment variables or .env):
    MODEL_PATH       checkpoint to load            (default checkpoints/best.pt)
    MODEL_ENCODER    encoder of that checkpoint    (default resnet18)
    MODEL_THRESHOLD  default probability cut-off   (default 0.5)
    CDSE_S3_ACCESS_KEY / CDSE_S3_SECRET_KEY        only for /predict (downloads a scene)
"""
from __future__ import annotations

import os
from datetime import date as Date
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.config import RAW_DIR, ROOT

app = FastAPI(title="Satellite Wildfire Detection", version="0.2.0",
              description="U-Net burned-area segmentation on Sentinel-2 L2A, returned as GeoJSON.")

CACHE_DIR = ROOT / "data" / "api_cache"
MAX_AREA_DEG2 = 0.5  # roughly 50 x 50 km around Portugal; keeps CPU inference to a few minutes


class PredictRequest(BaseModel):
    bbox: list[float] = Field(..., min_length=4, max_length=4,
                              description="west, south, east, north (EPSG:4326)")
    date: Date = Field(..., description="look for a scene within +-window_days of this date")
    window_days: int = Field(3, ge=0, le=15)
    max_cloud: float = Field(40.0, ge=0, le=100)
    threshold: float | None = Field(None, gt=0, lt=1)

    @field_validator("bbox")
    @classmethod
    def check_bbox(cls, b):
        w, s, e, n = b
        if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
            raise ValueError("bbox must be west < east, south < north, in degrees")
        if (e - w) * (n - s) > MAX_AREA_DEG2:
            raise ValueError(f"bbox too large (max {MAX_AREA_DEG2} square degrees)")
        return b


class SceneRequest(BaseModel):
    scene: str = Field(..., description="folder under data/raw, e.g. portugal_arganil/S2A_MSIL2A_...")
    threshold: float | None = Field(None, gt=0, lt=1)


def model_path() -> Path:
    return Path(os.environ.get("MODEL_PATH", ROOT / "checkpoints" / "best.pt"))


@lru_cache(maxsize=1)
def get_model():
    import torch
    from src.models.unet import build_unet

    path = model_path()
    if not path.exists():
        raise HTTPException(503, f"model checkpoint not found: {path}")
    model = build_unet(os.environ.get("MODEL_ENCODER", "resnet18"), pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


def default_threshold() -> float:
    return float(os.environ.get("MODEL_THRESHOLD", 0.5))


def run_model(scene_dir: Path, threshold: float | None) -> dict:
    from src.inference import mask_to_geojson, predict_probs
    from src.predict import load_scene

    image, transform, crs = load_scene(scene_dir)
    probs = predict_probs(get_model(), image)
    t = threshold or default_threshold()
    gj = mask_to_geojson(probs > t, transform, probs, crs=crs)
    date_file = scene_dir / "date.txt"
    gj["properties"] = {
        "scene": scene_dir.name,
        "scene_date": date_file.read_text().strip() if date_file.exists() else None,
        "threshold": t,
        "burned_fraction": round(float((probs > t).mean()), 5),
    }
    return gj


@app.get("/health")
def health():
    return {"status": "ok", "model": str(model_path()), "model_found": model_path().exists()}


@app.get("/scenes")
def scenes():
    """Scenes already downloaded to data/raw (usable with /predict/scene)."""
    return sorted(f"{d.parent.name}/{d.name}" for d in RAW_DIR.glob("*/*") if (d / "B02.tif").exists())


@app.post("/predict/scene")
def predict_scene(req: SceneRequest):
    """Predict on a scene that is already on disk (no download, no credentials)."""
    scene_dir = (RAW_DIR / req.scene).resolve()
    if RAW_DIR.resolve() not in scene_dir.parents or not (scene_dir / "B02.tif").exists():
        raise HTTPException(404, f"scene not found: {req.scene} (see GET /scenes)")
    return run_model(scene_dir, req.threshold)


@app.post("/predict")
def predict(req: PredictRequest):
    """Find the Sentinel-2 scene covering most of bbox (least cloudy on ties), download the crop, predict."""
    if not (os.environ.get("CDSE_S3_ACCESS_KEY") and os.environ.get("CDSE_S3_SECRET_KEY")):
        raise HTTPException(503, "CDSE_S3_ACCESS_KEY / CDSE_S3_SECRET_KEY are not set")
    from shapely.geometry import box, shape
    from src.data.sentinel import download_scene, search_scenes

    items = search_scenes(req.bbox, req.date, req.window_days, req.max_cloud)
    if not items:
        raise HTTPException(404, "no Sentinel-2 scene for this bbox/date (try a larger window_days)")
    area = box(*req.bbox)
    item = max(items, key=lambda it: (round(shape(it.geometry).intersection(area).area / area.area, 2),
                                      -it.properties.get("eo:cloud_cover", 100)))
    scene_dir = CACHE_DIR / f"{item.id}_{'_'.join(f'{v:.4f}' for v in req.bbox)}"
    if not (scene_dir / "date.txt").exists():
        download_scene(item, req.bbox, scene_dir)
    gj = run_model(scene_dir, req.threshold)
    gj["properties"]["cloud_cover"] = item.properties.get("eo:cloud_cover")
    return gj
