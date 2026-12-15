"""Dice + BCE loss for heavily imbalanced fire masks."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceBCELoss(nn.Module):
    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0,
                 pos_weight: float | None = None, eps: float = 1.0):
        super().__init__()
        self.dice_weight, self.bce_weight, self.eps = dice_weight, bce_weight, eps
        self.pos_weight = None if pos_weight is None else torch.tensor(pos_weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pw = None if self.pos_weight is None else self.pos_weight.to(logits.device)
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
        probs = torch.sigmoid(logits).flatten(1)
        t = target.flatten(1)
        inter = (probs * t).sum(1)
        dice = 1 - (2 * inter + self.eps) / (probs.sum(1) + t.sum(1) + self.eps)
        return self.bce_weight * bce + self.dice_weight * dice.mean()
