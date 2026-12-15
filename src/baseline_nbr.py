"""NBR-threshold baseline (no ML).  Example:
    python -m src.baseline_nbr --split test
Burned / burning pixels have low NBR, so pixels with NBR < threshold are flagged.
"""
import argparse

import numpy as np

from src.config import BANDS, PROCESSED_DIR
from src.data.preprocess import nbr
from src.metrics import segmentation_metrics

B8, B12 = BANDS.index("B08"), BANDS.index("B12")


def predict(image: np.ndarray, threshold: float) -> np.ndarray:
    return nbr(image[B8], image[B12]) < threshold


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--threshold", type=float, default=-0.1)
    args = p.parse_args()

    preds, targets = [], []
    for f in sorted((PROCESSED_DIR / args.split).glob("*.npz")):
        d = np.load(f)
        preds.append(predict(d["image"], args.threshold))
        targets.append(d["mask"])
    for k, v in segmentation_metrics(np.stack(preds), np.stack(targets)).items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
