import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from src.config import BANDS


class NormalizedUNet(nn.Module):
    """U-Net with per-channel standardisation built in.

    Reflectances are small (0.05-0.4), which trains badly as-is. mean/std are buffers:
    train.py fills them from the training set and they are saved inside the checkpoint,
    so evaluate / predict / preview need no extra files.
    """

    def __init__(self, net: nn.Module, in_channels: int):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.zeros(1, in_channels, 1, 1))
        self.register_buffer("std", torch.ones(1, in_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)


def build_unet(encoder: str = "resnet34", pretrained: bool = True, in_channels: int = len(BANDS)):
    """U-Net with a configurable encoder; outputs one logit channel (fire / non-fire).

    ImageNet weights expect 3 channels; smp adapts the first conv for other counts.
    """
    net = smp.Unet(
        encoder_name=encoder,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=in_channels,
        classes=1,
    )
    return NormalizedUNet(net, in_channels)
