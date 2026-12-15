import segmentation_models_pytorch as smp

from src.config import BANDS


def build_unet(encoder: str = "resnet34", pretrained: bool = True, in_channels: int = len(BANDS)):
    """U-Net with a configurable encoder; outputs one logit channel (fire / non-fire).

    ImageNet weights expect 3 channels; smp adapts the first conv for other counts.
    """
    return smp.Unet(
        encoder_name=encoder,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=in_channels,
        classes=1,
    )
