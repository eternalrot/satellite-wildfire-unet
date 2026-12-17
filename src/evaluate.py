"""Evaluate a checkpoint on a split.  Example:
    python -m src.evaluate --checkpoint checkpoints/best.pt --split test --encoder resnet18
The decision threshold is tuned for Dice on the val split (use --threshold 0.5 to skip).
"""
import argparse

import torch
from torch.utils.data import DataLoader

from src.config import PROCESSED_DIR
from src.data.dataset import PatchDataset
from src.metrics import segmentation_metrics
from src.models.unet import build_unet
from src.train import collect, tune_threshold


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--split", default="test")
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--threshold", type=float, help="fixed threshold; default: tune on val")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_unet(args.encoder, pretrained=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    def loader(split):
        return DataLoader(PatchDataset(PROCESSED_DIR / split), batch_size=16)

    t = args.threshold
    if t is None:
        probs, targets, _ = collect(model, loader("val"), device)
        t = tune_threshold(probs, targets)
        print(f"threshold tuned on val: {t:.2f}")
    probs, targets, _ = collect(model, loader(args.split), device)
    for k, v in segmentation_metrics(probs > t, targets).items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
