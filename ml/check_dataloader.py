"""Validate every batch without training. Run with python -m ml.check_dataloader."""

from collections import Counter
from math import ceil

import torch
from PIL import Image

from ml.dataset import build_dataloader
from ml.preprocessing import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, preprocess_image

EXPECTED_COUNTS = {"train": {0: 1072, 1: 3080}, "val": {0: 268, 1: 770}}
BATCH_SIZE = 8


def check_split(split: str) -> None:
    loader = build_dataloader(split, batch_size=BATCH_SIZE)
    expected_images = sum(EXPECTED_COUNTS[split].values())
    expected_batches = ceil(expected_images / BATCH_SIZE)
    counts = Counter()
    batches = 0
    minimum, maximum = float("inf"), float("-inf")
    mean = torch.tensor(IMAGENET_MEAN)
    std = torch.tensor(IMAGENET_STD)
    lower, upper = -mean / std, (1 - mean) / std

    for batches, (images, labels) in enumerate(loader, start=1):
        expected_size = min(BATCH_SIZE, expected_images - (batches - 1) * BATCH_SIZE)
        context = f"{split} batch {batches}"
        if images.shape != (expected_size, 3, IMAGE_SIZE, IMAGE_SIZE) or images.dtype != torch.float32:
            raise ValueError(f"{context}: unexpected image shape or dtype")
        if labels.shape != (expected_size,) or labels.dtype != torch.int64:
            raise ValueError(f"{context}: unexpected label shape or dtype")
        if not ((labels == 0) | (labels == 1)).all():
            raise ValueError(f"{context}: label outside {{0, 1}}")
        if not torch.isfinite(images).all():
            raise ValueError(f"{context}: non-finite image values")

        batch_min, batch_max = torch.aminmax(images.transpose(0, 1).reshape(3, -1), dim=1)
        if (batch_min < lower - 1e-5).any() or (batch_max > upper + 1e-5).any():
            raise ValueError(f"{context}: values outside the normalized channel ranges")
        minimum = min(minimum, batch_min.min().item())
        maximum = max(maximum, batch_max.max().item())
        counts.update(labels.tolist())

    if batches != expected_batches or len(loader) != expected_batches or counts != EXPECTED_COUNTS[split]:
        raise ValueError(f"{split}: unexpected batch count or label totals: {batches}, {counts}")

    if split == "val":
        path, _ = loader.dataset.samples[0]
        first, _ = loader.dataset[0]
        repeated, _ = loader.dataset[0]
        with Image.open(path) as image:
            inference = preprocess_image(image)
        if not torch.equal(first, repeated) or not torch.equal(first, inference):
            raise ValueError("Validation preprocessing differs between repeated calls or inference")

    print(
        f"{split}: {sum(counts.values())} images, {batches} batches, "
        f"NORMAL={counts[0]}, PNEUMONIA={counts[1]}, "
        f"range=[{minimum:.5f}, {maximum:.5f}]",
        flush=True,
    )


def main() -> None:
    torch.set_num_threads(1)
    with Image.new("L", (320, 160), 128) as image:
        rgb = preprocess_image(image)
    mean = rgb.new_tensor(IMAGENET_MEAN)
    std = rgb.new_tensor(IMAGENET_STD)
    if not torch.allclose(rgb[:, 112, 112] * std + mean, rgb.new_full((3,), 128 / 255)):
        raise ValueError("Grayscale conversion did not preserve intensity across RGB channels")
    if not torch.allclose(rgb[:, 0, 112] * std + mean, rgb.new_zeros(3), atol=1e-6):
        raise ValueError("Expected black padding above the landscape input")

    for split in EXPECTED_COUNTS:
        check_split(split)
    print("PASS: all batches checked and validation preprocessing is repeatable.")


if __name__ == "__main__":
    main()
