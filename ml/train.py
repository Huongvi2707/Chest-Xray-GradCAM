"""Train and validate ResNet18 using an explicitly cached ImageNet checkpoint."""

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights

from ml.dataset import PROJECT_ROOT, SPLITS, build_dataloader
from ml.model import CLASS_NAMES, build_resnet18, configure_trainable_layers, set_training_mode
from ml.preprocessing import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
METADATA = {
    "version": 1,
    "backbone": "resnet18",
    "class_names": list(CLASS_NAMES),
    "pretrained_weights": WEIGHTS.name,
    "preprocessing": {
        "color_mode": "RGB", "size": IMAGE_SIZE, "interpolation": "bilinear",
        "resize": "preserve_aspect_ratio", "padding": "center_black",
        "input_range": [0, 1], "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD),
    },
}


def make_criterion(samples, use_class_weights, device):
    weights = None
    if use_class_weights:
        counts = Counter(label for _, label in samples)
        if set(counts) != {0, 1}:
            raise ValueError("Class weighting requires both classes in Train.")
        weights = torch.tensor(
            [len(samples) / (2 * counts[label]) for label in range(2)], device=device,
        )
    return nn.CrossEntropyLoss(weight=weights, reduction="sum")


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    if training:
        set_training_mode(model)
    else:
        model.eval()

    loss_total = 0.0
    loss_weight = 0.0
    outcomes = torch.zeros(4, dtype=torch.int64, device=device)
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            numerator = criterion(logits, labels)
            denominator = labels.numel() if criterion.weight is None else criterion.weight[labels].sum()
            loss = numerator / denominator
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite cross-entropy loss.")

            if training:
                loss.backward()
                optimizer.step()

            loss_total += numerator.detach().item()
            loss_weight += float(denominator)
            predictions = logits.detach().argmax(dim=1)
            outcomes += torch.bincount(2 * labels + predictions, minlength=4)

    if loss_weight == 0:
        raise ValueError("The DataLoader produced no samples.")
    tn, fp, fn, tp = outcomes.tolist()
    return {
        "loss": loss_total / loss_weight,
        "accuracy": (tn + tp) / (tn + fp + fn + tp),
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
    }


def atomic_write(path, writer):
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_history(output, history):
    atomic_write(
        output / "history.json",
        lambda path: path.write_text(json.dumps(history, indent=2, allow_nan=False) + "\n", encoding="utf-8"),
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt in --output.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--head-epochs", type=int, default=5)
    parser.add_argument("--fine-tune-epochs", type=int, default=0)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--fine-tune-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--class-weights", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.head_epochs, args.batch_size, args.patience) < 1:
        parser.error("head-epochs, batch-size, and patience must be positive.")
    if min(args.fine_tune_epochs, args.num_workers, args.seed) < 0:
        parser.error("fine-tune-epochs, num-workers, and seed must be nonnegative.")
    if not all(math.isfinite(lr) and lr > 0 for lr in (args.head_lr, args.fine_tune_lr)):
        parser.error("Learning rates must be finite and positive.")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay must be finite and nonnegative.")
    return args


def train(args):
    config = {key: value for key, value in vars(args).items() if key not in {"output", "resume", "device"}}
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if use_cuda and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    device = torch.device("cuda" if use_cuda else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    output = args.output
    latest = output / "last.pt"
    best = output / "best.pt"

    if args.resume:
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["metadata"] != METADATA or saved["config"] != config:
            raise ValueError("Checkpoint metadata or training options differ from this run.")
        if not best.is_file():
            raise ValueError("Resume requires best.pt alongside last.pt.")
        model = build_resnet18()
        model.load_state_dict(saved.pop("state_dict"), strict=True)
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Use a new output directory or explicitly pass --resume.")
        saved = None
        # Preflight the cache before touching the Dataset or creating outputs.
        model = build_resnet18(weights=WEIGHTS)

    manifest_hashes = {
        split: hashlib.sha256((PROJECT_ROOT / "data" / "processed" / name).read_bytes()).hexdigest()
        for split, name in SPLITS.items()
    }
    if saved is not None and saved["manifest_hashes"] != manifest_hashes:
        raise ValueError("Train or Validation manifest differs from the checkpoint.")
    model.to(device)
    loader_args = {"batch_size": args.batch_size, "num_workers": args.num_workers, "seed": args.seed}
    train_loader = build_dataloader("train", **loader_args)
    val_loader = build_dataloader("val", **loader_args)
    criterion = make_criterion(train_loader.dataset.samples, args.class_weights, device)

    history = saved["history"] if saved else []
    best_loss = saved["best_loss"] if saved else float("inf")
    output.mkdir(parents=True, exist_ok=True)
    if saved:
        write_history(output, history)

    stages = ((args.head_epochs, args.head_lr), (args.fine_tune_epochs, args.fine_tune_lr))
    for stage, (epochs, lr) in enumerate(stages):
        if not epochs or (saved and stage < saved["stage"]):
            continue
        configure_trainable_layers(model, trainable_stages=stage)
        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=lr, weight_decay=args.weight_decay,
        )
        start_epoch, stage_best, stale = 0, float("inf"), 0
        if saved and stage == saved["stage"]:
            start_epoch, stage_best, stale = saved["stage_epoch"], saved["stage_best"], saved["stale"]
            if start_epoch >= epochs or stale >= args.patience:
                continue
            optimizer.load_state_dict(saved["optimizer_state_dict"])

        for epoch in range(start_epoch + 1, epochs + 1):
            # Current transforms are deterministic. Derive shuffle order from the global epoch.
            epoch_seed = args.seed + len(history) + 1
            train_loader.generator.manual_seed(epoch_seed)
            val_loader.generator.manual_seed(epoch_seed)
            train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
            val_metrics = run_epoch(model, val_loader, criterion, device)
            loss = val_metrics["loss"]
            if loss < stage_best:
                stage_best, stale = loss, 0
            else:
                stale += 1

            record = {
                "epoch": len(history) + 1, "stage": ("fc", "layer4+fc")[stage],
                "stage_epoch": epoch, "train": train_metrics, "val": val_metrics,
            }
            history.append(record)
            improved = loss < best_loss
            if improved:
                best_loss = loss
            checkpoint = {
                "metadata": METADATA, "config": config, "manifest_hashes": manifest_hashes,
                "seed": args.seed, "state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "history": history,
                "stage": stage, "stage_epoch": epoch, "stage_best": stage_best,
                "stale": stale, "best_loss": best_loss,
            }
            if improved:
                atomic_write(best, lambda path: torch.save(checkpoint, path))
            atomic_write(latest, lambda path: torch.save(checkpoint, path))
            write_history(output, history)
            print(json.dumps(record), flush=True)
            if stale >= args.patience:
                print(f"Early stopping in {record['stage']}.", flush=True)
                break


def main():
    try:
        train(parse_args())
    except (OSError, ValueError, FloatingPointError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
