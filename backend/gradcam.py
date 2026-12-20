"""Expose the shared Grad-CAM implementation to the web backend."""

from ml.gradcam import generate_gradcam, render_gradcam

__all__ = ["generate_gradcam", "render_gradcam"]
