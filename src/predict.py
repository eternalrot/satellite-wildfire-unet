"""Predict fire polygons for one downloaded scene and save GeoJSON (+ optional map).

    python -m src.predict --scene data/raw/portugal_centro/<scene_id> \
        --checkpoint checkpoints/best.pt --out out/pred.geojson --map out/map.html
"""
import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
import torch

from src.config import BANDS
from src.inference import mask_to_geojson, predict_probs
from src.models.unet import build_unet


def load_scene(scene_dir: Path):
    arrays = []
    for band in BANDS:
        with rasterio.open(scene_dir / f"{band}.tif") as src:
            arrays.append(src.read(1))
            transform, crs = src.transform, src.crs
    return np.stack(arrays).astype(np.float32) / 10000.0, transform, crs.to_string()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--out", default="pred.geojson")
    p.add_argument("--map")
    p.add_argument("--firms")
    p.add_argument("--firms-since", help="show hotspots from this date (YYYY-MM-DD) only")
    args = p.parse_args()

    image, transform, crs = load_scene(Path(args.scene))
    model = build_unet(args.encoder, pretrained=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    probs = predict_probs(model, image)
    gj = mask_to_geojson(probs > args.threshold, transform, probs, crs=crs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(gj))
    print(f"{len(gj['features'])} fire polygons -> {args.out}")

    if args.map:
        import pandas as pd
        from src.visualize import build_map
        firms = pd.read_csv(args.firms) if args.firms else None
        date_file = Path(args.scene) / "date.txt"
        until = date_file.read_text().strip() if date_file.exists() else None
        build_map(gj, firms, until=until, since=args.firms_since).save(args.map)
        print(f"map -> {args.map}")


if __name__ == "__main__":
    main()
