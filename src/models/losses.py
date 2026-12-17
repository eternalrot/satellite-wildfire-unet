"""Dice + BCE loss for heavily imbalanced fire masks."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceBCELoss(nn.Module):
    """BCE (optionally up-weighting fire pixels) + soft Dice over the whole batch.

    Dice is computed on the batch as one set, not per image: with per-image Dice every
    fire-free patch demands probabilities of exactly 0 and the model collapses to
    "predict nothing".
    """

    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0,
                 pos_weight: float | None = None, eps: float = 1.0):
        super().__init__()
        self.dice_weight, self.bce_weight, self.eps = dice_weight, bce_weight, eps
        self.pos_weight = None if pos_weight is None else torch.tensor(float(pos_weight))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pw = None if self.pos_weight is None else self.pos_weight.to(logits.device)
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
        probs = torch.sigmoid(logits)
        inter = (probs * target).sum()
        dice = 1 - (2 * inter + self.eps) / (probs.sum() + target.sum() + self.eps)
        return self.bce_weight * bce + self.dice_weight * dice
