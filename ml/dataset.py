"""CSV-backed PyTorch datasets for the existing train and validation splits."""

import csv
from pathlib import Path, PureWindowsPath

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ml.preprocessing import preprocess_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"train": "train.csv", "val": "val.csv"}
LABELS = {"0": "NORMAL", "1": "PNEUMONIA"}


class ChestXrayDataset(Dataset):
    def __init__(self, split: str, project_root: Path = PROJECT_ROOT):
        if split not in SPLITS:
            raise ValueError("Split must be 'train' or 'val'.")

        project_root = Path(project_root).resolve()
        manifest = project_root / "data" / "processed" / SPLITS[split]
        training_dir = (project_root / "data" / "chest_xray" / "train").resolve()
        self.samples: list[tuple[Path, int]] = []

        with manifest.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not {"filepath", "label", "class_name"}.issubset(reader.fieldnames or []):
                raise ValueError(f"{manifest}: missing required columns")
            for line, row in enumerate(reader, start=2):
                label = row["label"]
                if label not in LABELS or LABELS[label] != row["class_name"]:
                    raise ValueError(f"{manifest}:{line}: invalid label or class")
                if not row["filepath"]:
                    raise ValueError(f"{manifest}:{line}: missing image path")
                relative_path = Path(*PureWindowsPath(row["filepath"]).parts)
                path = (project_root / relative_path).resolve()
                if not path.is_relative_to(training_dir) or not path.is_file():
                    raise ValueError(f"{manifest}:{line}: invalid training image path: {path}")
                self.samples.append((path, int(label)))

        if not self.samples:
            raise ValueError(f"{manifest}: no samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        try:
            with Image.open(path) as image:
                return preprocess_image(image), label
        except OSError as exc:
            raise OSError(f"Cannot read image: {path}") from exc


def build_dataloader(
    split: str,
    batch_size: int = 8,
    num_workers: int = 0,
    seed: int = 42,
) -> DataLoader:
    return DataLoader(
        ChestXrayDataset(split),
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
        drop_last=False,
    )
