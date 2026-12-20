"""Run Grad-CAM on the TP/TN/FP/FN examples already selected for error analysis."""

import argparse
import csv
import json
import math
from collections import Counter

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as F

from ml.evaluate import CHECKPOINT, PROJECT_ROOT, TEST_ROOT, THRESHOLD, load_model
from ml.gradcam import generate_gradcam, project_heatmap, render_gradcam
from ml.model import CLASS_NAMES, gradcam_target_layer
from ml.preprocessing import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, preprocess_with_geometry
from src.prepare_dataset import calculate_hash

RUNS = PROJECT_ROOT / "runs"


def check_geometry():
    for size in ((301, 160), (160, 301), (224, 224)):
        with Image.new("RGB", size, "white") as image:
            tensor, (left, top, right, bottom) = preprocess_with_geometry(image)
            with ImageOps.pad(image, (224, 224), method=Image.Resampling.BILINEAR,
                              color=(0, 0, 0)) as reference:
                assert torch.equal(tensor, F.normalize(F.to_tensor(reference), IMAGENET_MEAN, IMAGENET_STD))
        canvas = torch.ones(IMAGE_SIZE, IMAGE_SIZE)
        canvas[top:bottom, left:right] = 0
        assert not project_heatmap(canvas, (left, top, right, bottom), size).any()
        canvas[top:bottom, left:right] = 1
        assert np.all(project_heatmap(canvas, (left, top, right, bottom), size) == 1)
        canvas[:] = float("inf")
        assert not project_heatmap(canvas, (left, top, right, bottom), size).any()


def check_example(model, row, output, alpha):
    source = PROJECT_ROOT / row["filepath"]
    if not source.resolve().is_relative_to(TEST_ROOT.resolve()):
        raise ValueError(f"Example outside Test: {source}")
    group = row["outcome"]
    label = CLASS_NAMES.index(source.parent.name)
    folder = output / group / source.stem
    folder.mkdir(parents=True)
    with Image.open(source) as image, image.convert("RGB") as original:
        original.save(folder / "original.png")
        # Exercise use from an outer inference_mode context.
        with torch.inference_mode():
            predicted_map = generate_gradcam(model, original)
        other_map = generate_gradcam(model, original, 1 - predicted_map.target_class)
        probability = predicted_map.p_pneumonia
        predicted = int(probability >= THRESHOLD)
        expected_group = {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}
        assert expected_group[label, predicted] == group
        assert math.isclose(probability, float(row["p_pneumonia"]), abs_tol=1e-5)
        assert predicted_map.target_class == predicted
        assert other_map.predicted_class == predicted
        maps = {}
        for result in (predicted_map, other_map):
            heat = result.heatmap
            assert heat.shape == (original.height, original.width)
            assert np.isfinite(heat).all() and 0 <= heat.min() <= heat.max() <= 1
            name = CLASS_NAMES[result.target_class].lower()
            heatmap, overlay = render_gradcam(original, heat, alpha)
            with heatmap, overlay:
                heatmap.save(folder / f"heatmap_{name}.png")
                overlay.save(folder / f"overlay_{name}.png")
            maps[CLASS_NAMES[result.target_class]] = {
                "nonzero_pixels": int(np.count_nonzero(heat)), "peak": float(heat.max()),
            }
        for path in folder.glob("*.png"):
            with Image.open(path) as exported:
                assert exported.size == original.size
                exported.verify()
    metadata = {
        "filepath": row["filepath"], "outcome": group, "true_class": CLASS_NAMES[label],
        "predicted_class": CLASS_NAMES[predicted], "p_pneumonia": probability,
        "predicted_cam_class": CLASS_NAMES[predicted_map.target_class],
        "width": heat.shape[1], "height": heat.shape[0], "alpha": alpha, "maps": maps,
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=0.45)
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        parser.error("--alpha must be between 0 and 1.")
    output = RUNS / "gradcam"
    if output.exists():
        parser.error(f"Output already exists: {output}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    report = json.loads((RUNS / "test-evaluation/report.json").read_text(encoding="utf-8"))
    digest = calculate_hash(CHECKPOINT)
    assert digest == report["checkpoint_sha256"]
    model = load_model(torch.device("cpu"))
    check_geometry()
    layer = gradcam_target_layer(model)
    hooks_before = (len(layer._forward_hooks), len(layer._backward_hooks))
    with (RUNS / "error-analysis/representative_images.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        examples = list(csv.DictReader(stream))

    summaries = [check_example(model, row, output, args.alpha) for row in examples]
    counts = Counter(row["outcome"] for row in summaries)
    assert set(counts) == {"TP", "TN", "FP", "FN"}
    assert (len(layer._forward_hooks), len(layer._backward_hooks)) == hooks_before
    assert all(parameter.grad is None for parameter in model.parameters())
    assert calculate_hash(CHECKPOINT) == digest
    summary = {
        "checkpoint_sha256": digest, "target_layer": "layer4.1.conv2", "device": "cpu",
        "torch": str(torch.__version__), "threshold": THRESHOLD, "counts": counts,
        "limitation": "Grad-CAM depicts class-logit saliency, not confirmed pathology localization.",
        "examples": summaries,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: {len(summaries)} images, {2 * len(summaries)} maps, matching predictions, "
          f"finite and aligned PNGs, no lingering hooks or parameter gradients. {dict(counts)}")


if __name__ == "__main__":
    main()
