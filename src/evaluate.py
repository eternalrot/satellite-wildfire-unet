"""Evaluate a checkpoint on a split.  Example:
    python -m src.evaluate --checkpoint checkpoints/best.pt --split test
"""
import argparse

import torch
from torch.utils.data import DataLoader

from src.config import PROCESSED_DIR
from src.data.dataset import PatchDataset
from src.models.unet import build_unet
from src.train import evaluate


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--encoder", default="resnet34")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_unet(args.encoder, pretrained=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    loader = DataLoader(PatchDataset(PROCESSED_DIR / args.split), batch_size=16)
    for k, v in evaluate(model, loader, device).items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
