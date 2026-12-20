"""Evaluate the fixed ResNet18 checkpoint on the original Test split."""

import argparse
import csv
import json
import platform
from collections import Counter
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ml.dataset import PROJECT_ROOT, SPLITS
from ml.model import CLASS_NAMES, build_resnet18
from ml.preprocessing import IMAGE_SIZE, preprocess_image
from ml.train import METADATA
from src.prepare_dataset import EXTENSIONS, calculate_hash, get_group_id

CHECKPOINT = PROJECT_ROOT / "ml" / "checkpoints" / "best.pt"
TEST_ROOT = PROJECT_ROOT / "data" / "chest_xray" / "test"
THRESHOLD = 0.5
EXPECTED = {"NORMAL": 234, "PNEUMONIA": 390}


def load_model(device, checkpoint=CHECKPOINT):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("metadata") != METADATA:
        raise ValueError("Checkpoint architecture, label order or preprocessing differs from the training pipeline.")
    manifests = saved.get("manifest_hashes")
    actual = {
        split: calculate_hash(PROJECT_ROOT / "data" / "processed" / filename)
        for split, filename in SPLITS.items()
    }
    if manifests != actual:
        raise ValueError("Train/Validation manifests do not match the checkpoint.")
    model = build_resnet18()
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def pneumonia_probability(model, images):
    logits = model(images)
    if logits.shape != (len(images), 2) or not torch.isfinite(logits).all():
        raise ValueError("Expected two finite logits per image.")
    return logits.softmax(dim=1)[:, 1]


def smoke_test(model, device):
    with Image.new("L", (320, 160), 128) as image:
        tensor = preprocess_image(image)
    if tensor.shape != (3, IMAGE_SIZE, IMAGE_SIZE) or tensor.dtype != torch.float32:
        raise ValueError("Unexpected preprocessed image shape or dtype.")
    probability = pneumonia_probability(model, tensor.unsqueeze(0).to(device))
    if not (0 <= probability.item() <= 1):
        raise ValueError("Invalid probability in smoke test.")
    print(f"PASS smoke test on {device}: metadata, manifests, strict model load, "
          "RGB preprocessing and finite two-logit forward pass.", flush=True)


def audit_test():
    references = {}
    for split, filename in SPLITS.items():
        with (PROJECT_ROOT / "data" / "processed" / filename).open(
            encoding="utf-8-sig", newline=""
        ) as source:
            rows = list(csv.DictReader(source))
        references[split] = (
            {row["sha256"].lower() for row in rows}, {row["group_id"] for row in rows}
        )

    counts = Counter()
    samples, matches = [], []
    for label, name in enumerate(CLASS_NAMES):
        files = sorted((TEST_ROOT / name).iterdir())
        for path in files:
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            if not path.resolve().is_relative_to(TEST_ROOT.resolve()):
                raise ValueError(f"Test path points outside Test: {path}")
            digest = calculate_hash(path)
            group = get_group_id(path.name, name)
            hash_hits = [split for split, (hashes, _) in references.items() if digest in hashes]
            group_hits = [split for split, (_, groups) in references.items() if group and group in groups]
            counts[name] += 1
            samples.append((path, label))
            if hash_hits or group_hits:
                matches.append({
                    "filepath": path.relative_to(PROJECT_ROOT).as_posix(),
                    "class_name": name, "sha256": digest, "sha256_matches": hash_hits,
                    "filename_group": group, "filename_group_matches": group_hits,
                })

    if counts != EXPECTED:
        raise ValueError(f"Unexpected Test class counts: {dict(counts)}")
    audit = {
        "exact_duplicate_test_images": sum(bool(row["sha256_matches"]) for row in matches),
        "filename_group_match_test_images": sum(bool(row["filename_group_matches"]) for row in matches),
        "by_reference_split": {
            split: {
                "sha256_matches": sum(split in row["sha256_matches"] for row in matches),
                "filename_group_matches": sum(split in row["filename_group_matches"] for row in matches),
            } for split in references
        },
        "matches": matches,
        "reference": "Test file bytes compared with SHA-256 values in checkpoint-matched manifests.",
    }
    print(f"Pre-evaluation audit: {audit['exact_duplicate_test_images']} Test images with exact "
          f"SHA-256 matches; {audit['filename_group_match_test_images']} with filename-group matches.",
          flush=True)
    return samples, audit


class TestImages(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            tensor = preprocess_image(image)
        return tensor, label, path.relative_to(PROJECT_ROOT).as_posix()


def evaluate(model, device, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, confusion_matrix, roc_auc_score

    samples, audit = audit_test()
    duplicates = audit["exact_duplicate_test_images"]
    if duplicates:
        print("WARNING: Test contains exact duplicates of development images. "
              "Full-set metrics are descriptive and do not establish independent performance.",
              flush=True)
    loader = DataLoader(TestImages(samples), batch_size=8, shuffle=False, num_workers=0)
    rows = []
    for images, labels, paths in loader:
        scores = pneumonia_probability(model, images.to(device)).tolist()
        for path, label, score in zip(paths, labels.tolist(), scores):
            prediction = int(score >= THRESHOLD)
            rows.append({
                "filepath": path, "label": label, "class_name": CLASS_NAMES[label],
                "p_pneumonia": score, "prediction": prediction,
                "predicted_class": CLASS_NAMES[prediction],
            })

    labels = [row["label"] for row in rows]
    predictions = [row["prediction"] for row in rows]
    scores = [row["p_pneumonia"] for row in rows]
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel().tolist()
    precision = tp / (tp + fp) if tp + fp else 0.0
    metrics = {
        "accuracy": (tp + tn) / len(rows), "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp), "precision": precision,
        "f1": 2 * tp / (2 * tp + fp + fn), "roc_auc": float(roc_auc_score(labels, scores)),
        "confusion_matrix": matrix.tolist(), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }
    report = {
        "checkpoint": CHECKPOINT.relative_to(PROJECT_ROOT).as_posix(),
        "checkpoint_sha256": calculate_hash(CHECKPOINT), "metadata": METADATA,
        "threshold": THRESHOLD, "positive_class": "PNEUMONIA",
        "image_count": len(rows), "class_counts": EXPECTED,
        "environment": {"python": platform.python_version(), "pytorch": str(torch.__version__),
                        "torchvision": torchvision.__version__, "device": str(device),
                        "platform": platform.platform()},
        "metrics": metrics,
        "audit": audit,
        "limitations": [
            "Filename-derived groups are proxies and cannot establish patient-level independence.",
            "SHA-256 detects byte-identical files, but not re-encoded or visually similar images.",
            "Results describe this dataset and are intended for research and education.",
        ],
    }
    if duplicates:
        report["limitations"].append(
            "Exact development/Test overlap invalidates an independent interpretation of these full-Test metrics."
        )

    output.mkdir(parents=True, exist_ok=False)
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    display = ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(cmap="Blues")
    display.ax_.set_title("Test confusion matrix (threshold 0.5)")
    display.figure_.savefig(output / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(display.figure_)
    roc = RocCurveDisplay.from_predictions(labels, scores, name="PNEUMONIA", pos_label=1)
    roc.ax_.plot([0, 1], [0, 1], "--", color="gray")
    roc.ax_.set_title("Test ROC curve")
    roc.figure_.savefig(output / "roc_curve.png", dpi=160, bbox_inches="tight")
    plt.close(roc.figure_)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "runs" / "test-evaluation")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    if not args.smoke_only and args.output.exists():
        parser.error("Output already exists. Choose a new directory.")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_model(device)
    smoke_test(model, device)
    if not args.smoke_only:
        evaluate(model, device, args.output)


if __name__ == "__main__":
    main()
