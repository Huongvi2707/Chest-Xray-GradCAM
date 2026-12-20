"""Load the trained model once and serialize CPU explanations."""

from base64 import b64encode
from io import BytesIO
from pathlib import Path
from threading import Lock

import torch
from PIL import Image

from backend.gradcam import generate_gradcam, render_gradcam
from ml.evaluate import CHECKPOINT, load_model
from ml.model import CLASS_NAMES
from src.prepare_dataset import calculate_hash


class GradCAMError(RuntimeError):
    pass


class InferenceService:
    def __init__(self, checkpoint: Path = CHECKPOINT):
        self.model = None
        self.version = None
        self._lock = Lock()
        try:
            model = load_model(torch.device("cpu"), checkpoint)
            version = f"resnet18-sha256:{calculate_hash(checkpoint)[:16]}"
        except Exception:
            # Startup remains available even when the checkpoint is missing or invalid.
            return
        self.model = model
        self.version = version

    @property
    def ready(self) -> bool:
        return self.model is not None

    def predict(self, image: Image.Image) -> dict:
        with self._lock:
            try:
                result = generate_gradcam(self.model, image)
                heatmap, overlay = render_gradcam(image, result.heatmap)
                with heatmap, overlay, BytesIO() as buffer:
                    overlay.save(buffer, format="JPEG", quality=90)
                    encoded = b64encode(buffer.getvalue()).decode("ascii")
            except Exception as exc:
                raise GradCAMError("The Grad-CAM operation failed.") from exc

        probabilities = {"NORMAL": 1 - result.p_pneumonia, "PNEUMONIA": result.p_pneumonia}
        label = CLASS_NAMES[result.predicted_class]
        return {
            "label": label,
            "probability": probabilities[label],
            "probabilities": probabilities,
            "model_version": self.version,
            "gradcam_class": CLASS_NAMES[result.target_class],
            "gradcam_data_url": f"data:image/jpeg;base64,{encoded}",
        }
