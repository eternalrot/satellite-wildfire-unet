"""Look at patches: true colour, SWIR false colour, label mask (and the model's prediction).

    python -m src.preview --split val --n 6 --out out/preview.png
    python -m src.preview --split test --checkpoint checkpoints/best.pt --encoder resnet18

Rows are patches with fire first, then a few without. Check that the red label boxes sit on
the dark/orange SWIR spots (B12-B8-B4 false colour makes burning and burnt ground stand out).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import BANDS, PROCESSED_DIR

IDX = {b: i for i, b in enumerate(BANDS)}


def stretch(rgb: np.ndarray, lo=2, hi=98) -> np.ndarray:
    out = np.empty_like(rgb)
    for k in range(3):
        a, b = np.percentile(rgb[..., k], [lo, hi])
        out[..., k] = np.clip((rgb[..., k] - a) / (b - a + 1e-6), 0, 1)
    return out


def composite(image: np.ndarray, bands) -> np.ndarray:
    return stretch(np.stack([image[IDX[b]] for b in bands], axis=-1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val")
    p.add_argument("--n", type=int, default=6, help="patches with fire to show")
    p.add_argument("--n-empty", type=int, default=2)
    p.add_argument("--checkpoint")
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--out", default="out/preview.png")
    args = p.parse_args()

    files = sorted((PROCESSED_DIR / args.split).glob("*.npz"))
    fire, empty = [], []
    for f in files:
        (fire if np.load(f)["mask"].any() else empty).append(f)
    rng = np.random.default_rng(0)
    pick = list(rng.permutation(fire)[: args.n]) + list(rng.permutation(empty)[: args.n_empty])
    if not pick:
        raise SystemExit(f"no patches in {PROCESSED_DIR / args.split}")

    model = None
    if args.checkpoint:
        import torch
        from src.models.unet import build_unet

        model = build_unet(args.encoder, pretrained=False)
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
        model.eval()

    cols = 4 if model else 3
    fig, axes = plt.subplots(len(pick), cols, figsize=(3.2 * cols, 3.2 * len(pick)), squeeze=False)
    for row, f in zip(axes, pick):
        d = np.load(f)
        img, mask = d["image"], d["mask"]
        row[0].imshow(composite(img, ["B04", "B03", "B02"]))
        row[1].imshow(composite(img, ["B12", "B08", "B04"]))
        row[2].imshow(composite(img, ["B12", "B08", "B04"]))
        row[2].contour(mask, levels=[0.5], colors="red", linewidths=1)
        row[0].set_title("true colour", fontsize=8)
        row[1].set_title("SWIR false colour", fontsize=8)
        row[2].set_title(f"label ({int(mask.sum())} px)", fontsize=8)
        row[0].set_ylabel(f.stem[-24:], fontsize=6)
        if model:
            import torch

            with torch.no_grad():
                prob = torch.sigmoid(model(torch.from_numpy(img)[None]))[0, 0].numpy()
            row[3].imshow(prob, vmin=0, vmax=1, cmap="magma")
            row[3].contour(mask, levels=[0.5], colors="cyan", linewidths=0.8)
            row[3].set_title(f"predicted prob (max {prob.max():.2f})", fontsize=8)
        for ax in row:
            ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=110)
    print(f"saved {args.out} ({len(pick)} patches)")


if __name__ == "__main__":
    main()
