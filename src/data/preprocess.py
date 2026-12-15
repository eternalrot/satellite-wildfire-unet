"""Pure-numpy helpers for building the dataset: NBR, masks, patching."""
from __future__ import annotations

import numpy as np


def nbr(b8: np.ndarray, b12: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalized Burn Ratio = (B8 - B12) / (B8 + B12)."""
    b8, b12 = b8.astype(np.float32), b12.astype(np.float32)
    return (b8 - b12) / (b8 + b12 + eps)


def hotspot_mask(shape, transform, lons, lats, buffer_px: int = 25, crs=None) -> np.ndarray:
    """Binary mask with a square buffer around each FIRMS hotspot.

    lons/lats are EPSG:4326. If the raster is in another CRS (Sentinel-2 is UTM), pass
    its `crs` so the points are reprojected before being converted to pixel indices.

    FIRMS accuracy is ~375 m, so with 10 m pixels buffer_px=25 is a +-250 m box.
    """
    from rasterio.transform import rowcol

    h, w = shape
    mask = np.zeros(shape, dtype=np.uint8)
    if len(lons) == 0:
        return mask
    if crs is not None and str(crs) != "EPSG:4326":
        from rasterio.warp import transform as warp_transform

        xs, ys = warp_transform("EPSG:4326", crs, list(lons), list(lats))
        lons, lats = np.asarray(xs), np.asarray(ys)
    rows, cols = rowcol(transform, lons, lats)
    for r, c in zip(rows, cols):
        if 0 <= r < h and 0 <= c < w:
            mask[max(0, r - buffer_px): r + buffer_px + 1,
                 max(0, c - buffer_px): c + buffer_px + 1] = 1
    return mask


def cut_patches(image: np.ndarray, mask: np.ndarray, size: int = 256, min_fire_frac: float = 0.0):
    """Yield (image_patch CxSxS, mask_patch SxS) tiles, dropping partial edge tiles.

    min_fire_frac > 0 keeps only tiles with at least that fraction of fire pixels.
    """
    _, h, w = image.shape
    for r in range(0, h - size + 1, size):
        for c in range(0, w - size + 1, size):
            m = mask[r:r + size, c:c + size]
            if m.mean() >= min_fire_frac:
                yield image[:, r:r + size, c:c + size], m
