"""PyTorch dataset over processed .npz patches (keys: image CxHxW float32, mask HxW)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class PatchDataset(Dataset):
    def __init__(self, root: Path, augment: bool = False, cache: bool = True, crop: int | None = None):
        """cache: keep all patches in RAM (each .npz is read from disk once, not every epoch).
        crop: random crop of this size per sample (training only) - 128 is ~4x faster than 256."""
        self.files = sorted(Path(root).glob("*.npz"))
        self.augment = augment
        self.crop = crop
        self._mem = {}
        self.cache = cache

    def _load(self, i):
        if i in self._mem:
            return self._mem[i]
        d = np.load(self.files[i])
        item = (d["image"].astype(np.float32), d["mask"].astype(np.float32))
        if self.cache:
            self._mem[i] = item
        return item

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i):
        img, mask = self._load(i)
        if self.crop and self.crop < img.shape[1]:
            r = np.random.randint(img.shape[1] - self.crop + 1)
            c = np.random.randint(img.shape[2] - self.crop + 1)
            img, mask = img[:, r:r + self.crop, c:c + self.crop], mask[r:r + self.crop, c:c + self.crop]
        if self.augment:
            img, mask = _augment(img, mask)
        return torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(mask))[None]


def _augment(img: np.ndarray, mask: np.ndarray):
    if np.random.rand() < 0.5:
        img, mask = img[:, :, ::-1], mask[:, ::-1]
    if np.random.rand() < 0.5:
        img, mask = img[:, ::-1, :], mask[::-1, :]
    k = np.random.randint(4)
    img, mask = np.rot90(img, k, axes=(1, 2)), np.rot90(mask, k)
    img = img * np.random.uniform(0.9, 1.1)  # brightness shift
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)
