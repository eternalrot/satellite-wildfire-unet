"""Run the U-Net on a full scene and turn the mask into GeoJSON polygons."""
from __future__ import annotations

import numpy as np
import torch


def _window(size: int) -> np.ndarray:
    """2-D weight that is ~1 in the middle of a tile and falls to ~0 at its edges."""
    w = np.hanning(size + 2)[1:-1]
    return np.outer(w, w).astype(np.float32) + 1e-3


@torch.no_grad()
def predict_probs(model, image: np.ndarray, size: int = 256, device: str = "cpu",
                  stride: int | None = None, batch: int = 8) -> np.ndarray:
    """Sliding-window prediction over a CxHxW image, stitched into HxW probabilities.

    Tiles overlap by half (stride = size // 2) and are blended with a Hann window, so the
    U-Net's weak predictions near tile borders do not leave a grid pattern. The scene is
    reflect-padded so border pixels also get centred tiles; nodata pixels (all bands 0)
    get probability 0.
    """
    model.eval().to(device)
    stride = stride or size // 2
    c, h, w = image.shape
    pad = size // 2
    ph = (-(h + 2 * pad - size)) % stride
    pw = (-(w + 2 * pad - size)) % stride
    img = np.pad(image, ((0, 0), (pad, pad + ph), (pad, pad + pw)), mode="reflect")
    H, W = img.shape[1:]
    acc = np.zeros((H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    win = _window(size)
    coords = [(r, q) for r in range(0, H - size + 1, stride) for q in range(0, W - size + 1, stride)]
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        x = torch.from_numpy(np.stack([img[:, r:r + size, q:q + size] for r, q in chunk])).float()
        out = torch.sigmoid(model(x.to(device)))[:, 0].cpu().numpy()
        for (r, q), o in zip(chunk, out):
            acc[r:r + size, q:q + size] += o * win
            wsum[r:r + size, q:q + size] += win
    probs = (acc / wsum)[pad:pad + h, pad:pad + w]
    probs[(image == 0).all(axis=0)] = 0.0
    return probs


def mask_to_geojson(mask: np.ndarray, transform, probs: np.ndarray | None = None,
                    crs: str = "EPSG:4326", min_pixels: int = 4) -> dict:
    """Polygonize a binary mask. `transform` is the affine transform of the mask grid.

    If the grid is not in EPSG:4326 pass its crs; coordinates are reprojected to lon/lat.
    """
    from rasterio.features import shapes
    from rasterio.warp import transform_geom
    from shapely.geometry import shape

    features = []
    for geom, value in shapes(mask.astype(np.uint8), mask=mask.astype(bool), transform=transform):
        if value != 1:
            continue
        poly = shape(geom)
        if poly.area == 0:
            continue
        if crs != "EPSG:4326":
            geom = transform_geom(crs, "EPSG:4326", geom)
        props = {}
        if probs is not None:
            # mean probability inside this polygon's bbox pixels (cheap confidence estimate)
            from rasterio.features import geometry_mask
            inside = ~geometry_mask([poly], mask.shape, transform)
            if inside.sum() < min_pixels:
                continue
            props["confidence"] = round(float(probs[inside].mean()), 3)
        features.append({"type": "Feature", "properties": props, "geometry": geom})
    return {"type": "FeatureCollection", "features": features}
