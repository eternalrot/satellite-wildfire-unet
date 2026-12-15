"""Download NASA FIRMS active-fire hotspots.

Docs: https://firms.modaps.eosdis.nasa.gov/api/area/
Needs a free MAP_KEY in the FIRMS_MAP_KEY environment variable.
"""
from __future__ import annotations

import argparse
import io
import os
from datetime import date, datetime, timedelta

import pandas as pd
import requests

from src.config import RAW_DIR, REGIONS

BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
MAX_DAY_RANGE = 5  # API limit per request


def fetch_hotspots(bbox, start: date, end: date, source: str = "VIIRS_SNPP_SP") -> pd.DataFrame:
    """Return hotspots inside bbox=(west, south, east, north) for [start, end]."""
    key = os.environ["FIRMS_MAP_KEY"]
    west, south, east, north = bbox
    frames, day = [], start
    while day <= end:
        span = min(MAX_DAY_RANGE, (end - day).days + 1)
        url = f"{BASE_URL}/{key}/{source}/{west},{south},{east},{north}/{span}/{day.isoformat()}"
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        if resp.text.strip():
            frames.append(pd.read_csv(io.StringIO(resp.text)))
        day += timedelta(days=span)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--region", required=True, choices=REGIONS)
    p.add_argument("--start", required=True, type=lambda s: datetime.strptime(s, "%Y-%m-%d").date())
    p.add_argument("--end", required=True, type=lambda s: datetime.strptime(s, "%Y-%m-%d").date())
    p.add_argument("--source", default="VIIRS_SNPP_SP")
    args = p.parse_args()

    df = fetch_hotspots(REGIONS[args.region]["bbox"], args.start, args.end, args.source)
    out = RAW_DIR / args.region / "firms.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} hotspots -> {out}")


if __name__ == "__main__":
    main()
