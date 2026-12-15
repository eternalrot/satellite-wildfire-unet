"""Train the U-Net.  Example:
    python -m src.train --encoder resnet34 --epochs 50 --batch-size 16
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import CHECKPOINT_DIR, PROCESSED_DIR
from src.data.dataset import PatchDataset
from src.metrics import segmentation_metrics
from src.models.losses import DiceBCELoss
from src.models.unet import build_unet


def evaluate(model, loader, device) -> dict:
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append((torch.sigmoid(model(x.to(device))) > 0.5).cpu().numpy())
            targets.append(y.numpy())
    return segmentation_metrics(np.concatenate(preds), np.concatenate(targets))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--no-pretrained", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_dl = DataLoader(PatchDataset(PROCESSED_DIR / "train", augment=True),
                          batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_dl = DataLoader(PatchDataset(PROCESSED_DIR / "val"), batch_size=args.batch_size)

    model = build_unet(args.encoder, pretrained=not args.no_pretrained).to(device)
    loss_fn = DiceBCELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item()
        m = evaluate(model, val_dl, device)
        print(f"epoch {epoch + 1}/{args.epochs} loss={total / len(train_dl):.4f} "
              f"val_iou={m['iou']:.4f} val_dice={m['dice']:.4f}")
        if m["iou"] > best:
            best = m["iou"]
            torch.save(model.state_dict(), CHECKPOINT_DIR / "best.pt")


if __name__ == "__main__":
    main()
