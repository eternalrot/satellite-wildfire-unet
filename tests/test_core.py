import numpy as np
import pytest

from src.data.preprocess import cut_patches, nbr
from src.metrics import segmentation_metrics


def test_nbr_range_and_sign():
    b8 = np.array([[0.5, 0.1]])
    b12 = np.array([[0.1, 0.5]])
    out = nbr(b8, b12)
    assert out[0, 0] > 0 > out[0, 1]
    assert np.all(np.abs(out) <= 1)


def test_cut_patches_shapes():
    img = np.zeros((6, 512, 512), dtype=np.float32)
    mask = np.zeros((512, 512), dtype=np.uint8)
    patches = list(cut_patches(img, mask, size=256))
    assert len(patches) == 4
    assert patches[0][0].shape == (6, 256, 256)


def test_metrics_perfect_and_empty():
    m = np.zeros((8, 8), dtype=bool)
    m[2:4, 2:4] = True
    perfect = segmentation_metrics(m, m)
    assert perfect["iou"] == pytest.approx(1.0)
    assert segmentation_metrics(~m, m)["recall"] == pytest.approx(0.0, abs=1e-6)


def test_dice_bce_loss_decreases_for_better_prediction():
    torch = pytest.importorskip("torch")
    from src.models.losses import DiceBCELoss

    target = torch.zeros(1, 1, 8, 8)
    target[..., 2:4, 2:4] = 1
    good = (target * 20) - 10
    bad = -good
    loss = DiceBCELoss()
    assert loss(good, target) < loss(bad, target)
