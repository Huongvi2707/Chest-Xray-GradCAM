"""Shared image preprocessing for training, validation and future inference."""

import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as F

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess_with_geometry(image: Image.Image) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """Return the normalized RGB tensor and the content box in input coordinates."""
    size = (IMAGE_SIZE, IMAGE_SIZE)
    with image.convert("RGB") as rgb:
        with ImageOps.contain(rgb, size, method=Image.Resampling.BILINEAR) as fitted:
            left = round((IMAGE_SIZE - fitted.width) * 0.5)
            top = round((IMAGE_SIZE - fitted.height) * 0.5)
            box = (left, top, left + fitted.width, top + fitted.height)
            with Image.new("RGB", size) as padded:
                padded.paste(fitted, (left, top))
                tensor = F.to_tensor(padded)
    return F.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD), box


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Preserve aspect ratio and field of view, returning normalized RGB CHW."""
    tensor, _ = preprocess_with_geometry(image)
    return tensor
