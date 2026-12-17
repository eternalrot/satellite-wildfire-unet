"""NBR-threshold baseline (no ML).  Example:
    python -m src.baseline_nbr --split test
Burned / burning pixels have low NBR, so pixels with NBR < threshold are flagged. The
threshold is tuned for Dice on the val split (like the U-Net's), unless --threshold is given.
"""
import argparse

import numpy as np

from src.config import BANDS, PROCESSED_DIR
from src.data.preprocess import nbr
from src.metrics import segmentation_metrics

B8, B12 = BANDS.index("B08"), BANDS.index("B12")


def predict(image: np.ndarray, threshold: float) -> np.ndarray:
    return nbr(image[B8], image[B12]) < threshold


def load_split(split: str):
    index, targets = [], []
    for f in sorted((PROCESSED_DIR / split).glob("*.npz")):
        d = np.load(f)
        index.append(nbr(d["image"][B8], d["image"][B12]))
        targets.append(d["mask"])
    return (np.stack(index), np.stack(targets)) if index else (None, None)


def tune(index: np.ndarray, targets: np.ndarray) -> float:
    grid = np.linspace(-0.4, 0.4, 33)
    return float(max(grid, key=lambda t: segmentation_metrics(index < t, targets)["dice"]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--threshold", type=float, help="fixed NBR threshold; default: tune on val")
    args = p.parse_args()

    t = args.threshold
    if t is None:
        v_idx, v_tgt = load_split("val")
        t = tune(v_idx, v_tgt) if v_idx is not None and v_tgt.any() else -0.1
        print(f"NBR threshold tuned on val: {t:.3f}")
    index, targets = load_split(args.split)
    for k, v in segmentation_metrics(index < t, targets).items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
