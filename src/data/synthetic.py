"""Synthetic fire patches for smoke-testing the pipeline without real data.

    python -m src.data.synthetic --n-train 200 --n-val 40 --n-test 40

Fire pixels get low B8 / high B12 (SWIR hot spot) on a noisy "land" background,
and clouds are added as bright blobs in all bands (the hard negative).
NOT real data: use it only to check that train / evaluate / baseline run end to end.
"""
from __future__ import annotations

import argparse

import numpy as np

from src.config import BANDS, PATCH_SIZE, PROCESSED_DIR


def _blob(size: int, rng: np.random.Generator, radius: float) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    cy, cx = rng.integers(20, size - 20, 2)
    return ((yy - cy) ** 2 + (xx - cx) ** 2) < radius ** 2


def make_patch(rng: np.random.Generator, size: int = PATCH_SIZE):
    img = rng.normal(0.15, 0.03, (len(BANDS), size, size)).astype(np.float32)
    img[BANDS.index("B08")] += 0.20  # healthy vegetation: bright NIR
    mask = np.zeros((size, size), dtype=np.uint8)

    for _ in range(rng.integers(0, 3)):  # fires
        blob = _blob(size, rng, rng.uniform(4, 12))
        mask[blob] = 1
        img[BANDS.index("B12"), blob] += rng.uniform(0.35, 0.6)
        img[BANDS.index("B11"), blob] += rng.uniform(0.2, 0.4)
        img[BANDS.index("B08"), blob] -= 0.15
    if rng.random() < 0.4:  # cloud: bright everywhere, not fire
        cloud = _blob(size, rng, rng.uniform(15, 40))
        img[:, cloud] += 0.4
    return np.clip(img, 0, 1), mask


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-train", type=int, default=200)
    p.add_argument("--n-val", type=int, default=40)
    p.add_argument("--n-test", type=int, default=40)
    p.add_argument("--out", default=str(PROCESSED_DIR))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    from pathlib import Path

    for split, n in [("train", args.n_train), ("val", args.n_val), ("test", args.n_test)]:
        d = Path(args.out) / split
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img, mask = make_patch(rng)
            np.savez_compressed(d / f"synthetic_{i:04d}.npz", image=img, mask=mask)
        print(f"{split}: {n} patches -> {d}")


if __name__ == "__main__":
    main()
