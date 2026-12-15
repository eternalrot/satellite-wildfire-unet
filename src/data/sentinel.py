"""Find and download Sentinel-2 L2A scenes from the Copernicus Data Space (CDSE).

Search uses the public STAC API (no login). Download reads the band files over
CDSE's S3 endpoint and needs S3 keys: https://eodata-s3keysmanager.dataspace.copernicus.eu/
    export CDSE_S3_ACCESS_KEY=...   export CDSE_S3_SECRET_KEY=...

NOTE: written without network access to CDSE, so the STAC asset keys below
(B02_10m ... B12_20m) and the S3 reads are UNTESTED. If a KeyError shows the real
asset names, fix ASSET_KEYS.  Example:
    python -m src.data.sentinel --region portugal_centro --date 2025-08-14
"""
from __future__ import annotations

import argparse
import os
from datetime import date, datetime, timedelta

import numpy as np
import rasterio
from rasterio.windows import from_bounds

from src.config import BANDS, RAW_DIR, REGIONS

STAC_URL = "https://stac.dataspace.copernicus.eu/v1"
COLLECTION = "sentinel-2-l2a"
S3_ENDPOINT = "eodata.dataspace.copernicus.eu"

# band -> STAC asset key (verify against a real item: print(item.assets.keys()))
ASSET_KEYS = {
    "B02": "B02_10m", "B03": "B03_10m", "B04": "B04_10m", "B08": "B08_10m",
    "B11": "B11_20m", "B12": "B12_20m",
}


def search_scenes(bbox, day: date, window_days: int = 2, max_cloud: float = 40.0):
    """Scenes covering bbox within +-window_days of `day`, least cloudy first."""
    from pystac_client import Client

    client = Client.open(STAC_URL)
    start, end = day - timedelta(days=window_days), day + timedelta(days=window_days)
    search = client.search(
        collections=[COLLECTION], bbox=bbox,
        datetime=f"{start.isoformat()}/{end.isoformat()}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    return sorted(search.items(), key=lambda it: it.properties.get("eo:cloud_cover", 100))


def pick_per_tile(items, n: int = 1):
    """Best (least cloudy, items must be sorted) n scenes for each MGRS tile."""
    import re

    counts, picked = {}, []
    for it in items:
        m = re.search(r"_T(\d{2}[A-Z]{3})_", it.id)
        tile = m.group(1) if m else it.id
        if counts.get(tile, 0) < n:
            counts[tile] = counts.get(tile, 0) + 1
            picked.append(it)
    return picked


def download_scene(item, bbox, out_dir) -> None:
    """Write B02..B12 cropped to bbox, all resampled to the 10 m grid of B02 (GeoTIFF)."""
    from pathlib import Path
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import boto3
    from rasterio.session import AWSSession

    session = AWSSession(boto3.Session(
        aws_access_key_id=os.environ["CDSE_S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["CDSE_S3_SECRET_KEY"],
    ))
    # credentials go through the session; only non-credential options may be set on Env
    env = rasterio.Env(session, AWS_S3_ENDPOINT=S3_ENDPOINT, AWS_VIRTUAL_HOSTING="FALSE",
                       AWS_HTTPS="YES")
    with env:
        ref_shape = ref_transform = ref_crs = None
        for band in BANDS:
            href = item.assets[ASSET_KEYS[band]].href.replace("s3://", "/vsis3/")
            with rasterio.open(href) as src:
                bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
                win = from_bounds(*bounds, transform=src.transform)
                if ref_shape is None:  # first band (B02, 10 m) defines the grid
                    win = win.round_offsets().round_lengths()
                    data = src.read(1, window=win)
                    ref_shape, ref_crs = data.shape, src.crs
                    ref_transform = src.window_transform(win)
                else:
                    data = src.read(1, window=win, out_shape=ref_shape,
                                    resampling=Resampling.bilinear)
            with rasterio.open(out_dir / f"{band}.tif", "w", driver="GTiff", height=ref_shape[0],
                               width=ref_shape[1], count=1, dtype=data.dtype,
                               crs=ref_crs, transform=ref_transform, compress="deflate") as dst:
                dst.write(data, 1)
    day = item.datetime.date().isoformat()
    (out_dir / "date.txt").write_text(day)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--region", required=True, choices=REGIONS)
    p.add_argument("--date", required=True, type=lambda s: datetime.strptime(s, "%Y-%m-%d").date())
    p.add_argument("--window-days", type=int, default=2)
    p.add_argument("--max-cloud", type=float, default=40.0)
    p.add_argument("--n", type=int, default=1, help="scenes to download per tile")
    args = p.parse_args()

    bbox = REGIONS[args.region]["bbox"]
    items = search_scenes(bbox, args.date, args.window_days, args.max_cloud)
    print(f"{len(items)} scenes found")
    for item in pick_per_tile(items, args.n):
        out = RAW_DIR / args.region / item.id
        print(f"downloading {item.id} (cloud {item.properties.get('eo:cloud_cover')}) -> {out}")
        download_scene(item, bbox, out)


if __name__ == "__main__":
    main()
