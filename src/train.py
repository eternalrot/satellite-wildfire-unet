"""Train the U-Net.  Example:
    python -m src.train --encoder resnet18 --epochs 30 --crop 128 --patience 6
The checkpoint with the best (val IoU, then lowest val loss) is saved to checkpoints/best.pt.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import CHECKPOINT_DIR, PROCESSED_DIR
from src.data.dataset import PatchDataset
from src.metrics import segmentation_metrics
from src.models.losses import DiceBCELoss
from src.models.unet import build_unet


def collect(model, loader, device, loss_fn=None):
    """Probabilities, targets and (optionally) the mean loss over a loader."""
    model.eval()
    probs, targets, total, n = [], [], 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            if loss_fn is not None:
                total += loss_fn(logits, y.to(device)).item() * len(x)
                n += len(x)
            probs.append(torch.sigmoid(logits).cpu().numpy())
            targets.append(y.numpy())
    return np.concatenate(probs), np.concatenate(targets), (total / n if n else None)


def evaluate(model, loader, device, threshold: float = 0.5, loss_fn=None) -> dict:
    probs, targets, loss = collect(model, loader, device, loss_fn)
    out = segmentation_metrics(probs > threshold, targets)
    if loss is not None:
        out["loss"] = loss
    return out


def tune_threshold(probs: np.ndarray, targets: np.ndarray) -> float:
    """Threshold that maximises Dice (fire is rare, so 0.5 is rarely the best cut)."""
    if not targets.any():
        return 0.5
    grid = np.linspace(0.05, 0.95, 19)
    return float(max(grid, key=lambda t: segmentation_metrics(probs > t, targets)["dice"]))


def dataset_stats(ds: PatchDataset):
    """Per-channel mean/std of the images and the fire fraction of the masks."""
    s = s2 = None
    n = fire = 0
    for f in ds.files:
        d = np.load(f)
        img = d["image"].astype(np.float64)
        if s is None:
            s, s2 = np.zeros(img.shape[0]), np.zeros(img.shape[0])
        s += img.sum(axis=(1, 2))
        s2 += (img ** 2).sum(axis=(1, 2))
        n += img.shape[1] * img.shape[2]
        fire += int(d["mask"].sum())
    mean = s / n
    return mean, np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-12)), fire / n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--crop", type=int, default=0,
                   help="train on random crops of this size (e.g. 128: ~4x faster epochs); val stays full size")
    p.add_argument("--patience", type=int, default=0,
                   help="stop after this many epochs without a better val score (0 = never)")
    p.add_argument("--out", default="best.pt", help="checkpoint file name inside checkpoints/")
    p.add_argument("--workers", type=int, default=0,
                   help="DataLoader workers; 0 is fastest on Windows with the in-RAM cache")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(os.cpu_count() or 1)
    train_ds = PatchDataset(PROCESSED_DIR / "train", augment=True, crop=args.crop or None)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                          persistent_workers=args.workers > 0)
    val_dl = DataLoader(PatchDataset(PROCESSED_DIR / "val"), batch_size=args.batch_size)

    mean, std, fire_frac = dataset_stats(train_ds)
    pos_weight = float(np.clip(np.sqrt((1 - fire_frac) / max(fire_frac, 1e-6)), 1.0, 20.0))
    print(f"train: {len(train_ds)} patches, fire fraction {fire_frac:.4f}, pos_weight {pos_weight:.1f}")

    model = build_unet(args.encoder, pretrained=not args.no_pretrained).to(device)
    model.mean.copy_(torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1))
    model.std.copy_(torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1))
    loss_fn = DiceBCELoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    best = (-1.0, float("-inf"))
    since_best = 0
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        m = evaluate(model, val_dl, device, loss_fn=loss_fn)
        print(f"epoch {epoch + 1}/{args.epochs} loss={total / len(train_dl):.4f} "
              f"val_loss={m['loss']:.4f} val_iou={m['iou']:.4f} val_dice={m['dice']:.4f} "
              f"P={m['precision']:.3f} R={m['recall']:.3f} ({time.time() - t0:.0f}s)")
        key = (m["iou"], -m["loss"])
        if key > best:
            best, since_best = key, 0
            torch.save(model.state_dict(), CHECKPOINT_DIR / args.out)
        else:
            since_best += 1
            if args.patience and since_best >= args.patience:
                print(f"no improvement for {args.patience} epochs, stopping")
                break


if __name__ == "__main__":
    main()
