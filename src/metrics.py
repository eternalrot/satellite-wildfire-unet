"""Segmentation metrics on binary numpy masks."""
import numpy as np


def segmentation_metrics(pred: np.ndarray, target: np.ndarray, eps: float = 1e-9) -> dict:
    pred, target = pred.astype(bool), target.astype(bool)
    tp = np.logical_and(pred, target).sum()
    fp = np.logical_and(pred, ~target).sum()
    fn = np.logical_and(~pred, target).sum()
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return {
        "iou": float(tp / (tp + fp + fn + eps)),
        "dice": float(2 * tp / (2 * tp + fp + fn + eps)),
        "precision": float(precision),
        "recall": float(recall),
    }
