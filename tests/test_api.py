import numpy as np
import rasterio
import torch
from fastapi.testclient import TestClient
from rasterio.transform import from_origin

from src.config import BANDS


def make_scene(root, name="test_region/S2A_TEST_T29TNE", size=96):
    d = root / name
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for band in BANDS:
        with rasterio.open(d / f"{band}.tif", "w", driver="GTiff", height=size, width=size, count=1,
                           dtype="uint16", crs="EPSG:32629", transform=from_origin(600000, 4400000, 10, 10)) as dst:
            dst.write(rng.integers(100, 4000, (size, size), dtype="uint16"), 1)
    (d / "date.txt").write_text("2025-08-23")
    return name


def client(tmp_path, monkeypatch):
    import api.main as api
    from src.models.unet import build_unet

    ckpt = tmp_path / "m.pt"
    torch.save(build_unet("resnet18", pretrained=False).state_dict(), ckpt)
    monkeypatch.setenv("MODEL_PATH", str(ckpt))
    monkeypatch.setenv("MODEL_ENCODER", "resnet18")
    monkeypatch.setattr(api, "RAW_DIR", tmp_path / "raw")
    api.get_model.cache_clear()
    return TestClient(api.app)


def test_health_scenes_and_predict_scene(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    name = make_scene(tmp_path / "raw")

    h = c.get("/health").json()
    assert h["status"] == "ok" and h["model_found"]
    assert c.get("/scenes").json() == [name]

    r = c.post("/predict/scene", json={"scene": name, "threshold": 0.01})
    assert r.status_code == 200
    gj = r.json()
    assert gj["type"] == "FeatureCollection"
    assert gj["properties"]["scene_date"] == "2025-08-23"
    if gj["features"]:
        lon, lat = gj["features"][0]["geometry"]["coordinates"][0][0]
        assert -10 < lon < -7 and 38 < lat < 41  # reprojected from UTM 29N to lon/lat


def test_bad_requests(tmp_path, monkeypatch):
    c = client(tmp_path, monkeypatch)
    (tmp_path / "raw").mkdir()
    assert c.post("/predict/scene", json={"scene": "../../etc"}).status_code == 404
    assert c.post("/predict", json={"bbox": [-8, 40, -9, 41], "date": "2025-08-20"}).status_code == 422
    assert c.post("/predict", json={"bbox": [-10, 38, -6, 42], "date": "2025-08-20"}).status_code == 422
    monkeypatch.delenv("CDSE_S3_ACCESS_KEY", raising=False)
    r = c.post("/predict", json={"bbox": [-8.1, 40.0, -7.9, 40.2], "date": "2025-08-20"})
    assert r.status_code == 503
