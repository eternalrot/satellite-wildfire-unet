import numpy as np
import pytest

from src.data.preprocess import hotspot_mask
from src.data.synthetic import make_patch


def test_synthetic_patch_has_fire_signal():
    rng = np.random.default_rng(1)
    for _ in range(20):
        img, mask = make_patch(rng, size=64)
        if mask.any():
            from src.config import BANDS
            b12 = img[BANDS.index("B12")]
            assert b12[mask == 1].mean() > b12[mask == 0].mean()
            return
    pytest.fail("no fire generated in 20 patches")


def test_hotspot_mask_buffer():
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    tr = from_origin(10.0, 50.0, 0.0001, 0.0001)  # ~10 m pixels
    m = hotspot_mask((100, 100), tr, np.array([10.005]), np.array([49.995]), buffer_px=5)
    assert m[50, 50] == 1 and m.sum() == 11 * 11


def test_inference_geojson_roundtrip():
    pytest.importorskip("torch")
    pytest.importorskip("rasterio")
    pytest.importorskip("shapely")
    import torch
    from rasterio.transform import from_origin
    from src.inference import mask_to_geojson, predict_probs

    class Dummy(torch.nn.Module):
        def forward(self, x):  # "fire" wherever band 5 (B12) is high
            return (x[:, 5:6] - 0.5) * 20

    img = np.zeros((6, 300, 300), dtype=np.float32)  # not a multiple of 256 on purpose
    img[5, 100:120, 50:80] = 1.0
    probs = predict_probs(Dummy(), img)
    assert probs.shape == (300, 300)
    gj = mask_to_geojson(probs > 0.5, from_origin(10.0, 50.0, 0.0001, 0.0001), probs)
    assert len(gj["features"]) == 1
    assert gj["features"][0]["properties"]["confidence"] > 0.9


def test_hotspot_mask_reprojects_from_lonlat_to_utm():
    pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    from rasterio.warp import transform as warp_transform

    # raster in UTM 29N, 10 m pixels, upper-left corner near Portugal
    x0, y0 = 600000.0, 4400000.0
    tr = from_origin(x0, y0, 10, 10)
    lon, lat = warp_transform("EPSG:32629", "EPSG:4326", [x0 + 1005.0], [y0 - 505.0])
    m = hotspot_mask((200, 200), tr, np.array(lon), np.array(lat), buffer_px=2, crs="EPSG:32629")
    rows, cols = np.nonzero(m)
    assert m.sum() == 25 and abs(rows.mean() - 50) < 1 and abs(cols.mean() - 100) < 1

