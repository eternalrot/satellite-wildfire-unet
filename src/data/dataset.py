"""PyTorch dataset over processed .npz patches (keys: image CxHxW float32, mask HxW)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class PatchDataset(Dataset):
    def __init__(self, root: Path, augment: bool = False):
        self.files = sorted(Path(root).glob("*.npz"))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        img, mask = d["image"].astype(np.float32), d["mask"].astype(np.float32)
        if self.augment:
            img, mask = _augment(img, mask)
        return torch.from_numpy(img), torch.from_numpy(mask)[None]


def _augment(img: np.ndarray, mask: np.ndarray):
    if np.random.rand() < 0.5:
        img, mask = img[:, :, ::-1], mask[:, ::-1]
    if np.random.rand() < 0.5:
        img, mask = img[:, ::-1, :], mask[::-1, :]
    k = np.random.randint(4)
    img, mask = np.rot90(img, k, axes=(1, 2)), np.rot90(mask, k)
    img = img * np.random.uniform(0.9, 1.1)  # brightness shift
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)
