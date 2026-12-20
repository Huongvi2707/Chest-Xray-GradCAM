"""Grad-CAM for a loaded ResNet18 in evaluation mode."""

from dataclasses import dataclass
from threading import Lock

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F
from torchvision.models.resnet import ResNet

from ml.model import gradcam_target_layer
from ml.preprocessing import IMAGE_SIZE, preprocess_with_geometry

_HOOK_LOCK = Lock()


@dataclass
class GradCAMResult:
    target_class: int
    predicted_class: int
    p_pneumonia: float
    heatmap: np.ndarray


def project_heatmap(cam: torch.Tensor, box: tuple[int, int, int, int],
                    original_size: tuple[int, int]) -> np.ndarray:
    """Upsample to model input, remove padding, and normalize in original coordinates."""
    cam = torch.where(torch.isfinite(cam), cam, 0).clamp_min(0)
    canvas = F.interpolate(cam[None, None], (IMAGE_SIZE, IMAGE_SIZE),
                           mode="bilinear", align_corners=False)[0, 0]
    left, top, right, bottom = box
    content = canvas[top:bottom, left:right]
    if not content.numel() or not torch.isfinite(content).all():
        return np.zeros(original_size[::-1], dtype=np.float32)
    peak = content.max()
    if peak <= 0:
        return np.zeros(original_size[::-1], dtype=np.float32)
    with Image.fromarray((content / peak).detach().cpu().numpy()) as cropped:
        with cropped.resize(original_size, Image.Resampling.BILINEAR) as aligned:
            return np.asarray(aligned, dtype=np.float32).clip(0, 1)


@torch.inference_mode(False)
@torch.enable_grad()
def generate_gradcam(model: ResNet, image: Image.Image,
                     target_class: int | None = None) -> GradCAMResult:
    """Explain the selected logit, or the predicted logit when no class is given."""
    if model.training:
        raise ValueError("Grad-CAM requires model.eval().")
    if target_class not in (None, 0, 1):
        raise ValueError("target_class must be 0, 1, or None.")

    tensor, box = preprocess_with_geometry(image)
    inputs = tensor.unsqueeze(0).to(next(model.parameters()).device).requires_grad_(True)
    activation = gradient = None
    tensor_hooks = []

    def capture_gradient(value):
        nonlocal gradient
        gradient = value.detach()

    def capture_activation(_module, _inputs, output):
        nonlocal activation
        activation = output.detach()
        tensor_hooks.append(output.register_hook(capture_gradient))

    with _HOOK_LOCK:
        handle = gradcam_target_layer(model).register_forward_hook(capture_activation)
        try:
            logits = model(inputs)
            if logits.shape != (1, 2) or not torch.isfinite(logits).all():
                raise ValueError("Expected two finite logits.")
            probability = logits.detach().softmax(dim=1)[0, 1].item()
            predicted = int(probability >= 0.5)
            selected = predicted if target_class is None else target_class
            # Request the input gradient to traverse the graph without filling parameter .grad.
            torch.autograd.grad(logits[0, selected], inputs)
        finally:
            handle.remove()
            for hook in tensor_hooks:
                hook.remove()

    if activation is None or gradient is None:
        raise RuntimeError("Grad-CAM hooks did not capture activation and gradient.")
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = (activation * weights).sum(dim=1)[0].relu()
    return GradCAMResult(selected, predicted, probability, project_heatmap(cam, box, image.size))


def render_gradcam(image: Image.Image, heatmap: np.ndarray,
                   alpha: float = 0.45) -> tuple[Image.Image, Image.Image]:
    """Return a colored heatmap and an overlay whose opacity scales with saliency."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1.")
    if heatmap.shape != (image.height, image.width) or not np.isfinite(heatmap).all():
        raise ValueError("Heatmap must be finite and aligned to the original image.")
    intensity = heatmap.clip(0, 1)
    with Image.fromarray(np.rint(255 * intensity).astype(np.uint8)) as grayscale:
        colors = ImageOps.colorize(grayscale, "black", "yellow", mid="red")
    with Image.fromarray(np.rint(255 * alpha * intensity).astype(np.uint8)) as mask:
        with image.convert("RGB") as original:
            overlay = Image.composite(colors, original, mask)
    return colors, overlay
