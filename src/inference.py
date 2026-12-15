"""Run the U-Net on a full scene and turn the mask into GeoJSON polygons."""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def predict_probs(model, image: np.ndarray, size: int = 256, device: str = "cpu") -> np.ndarray:
    """Tile a CxHxW image into size x size windows, predict, stitch back to HxW probabilities.

    Edge tiles are zero-padded, so scenes need not be multiples of `size`.
    """
    model.eval().to(device)
    _, h, w = image.shape
    probs = np.zeros((h, w), dtype=np.float32)
    for r in range(0, h, size):
        for c in range(0, w, size):
            tile = image[:, r:r + size, c:c + size]
            th, tw = tile.shape[1:]
            pad = np.zeros((image.shape[0], size, size), dtype=np.float32)
            pad[:, :th, :tw] = tile
            out = torch.sigmoid(model(torch.from_numpy(pad)[None].to(device)))[0, 0].cpu().numpy()
            probs[r:r + th, c:c + tw] = out[:th, :tw]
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
