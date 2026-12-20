
from pathlib import Path
from collections import defaultdict
import re

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "chest_xray"

DATASETS = ["train", "val", "test"]
CLASSES = ["NORMAL", "PNEUMONIA"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_group_id(filename, class_name):
    if class_name == "PNEUMONIA":
        match = re.search(
            r"person(\d+)_", filename, re.IGNORECASE
        )
        if match:
            return f"person{match.group(1)}"

    elif class_name == "NORMAL":
        match = re.search(
            r"(IM-\d+)-", filename, re.IGNORECASE
        )
        if match:
            return match.group(1).upper()

    return None


def collect_ids(dataset, class_name):
    folder = DATA_DIR / dataset / class_name
    groups = defaultdict(list)

    if not folder.is_dir():
        print(f"Khong tim thay: {folder}")
        return groups

    for file in folder.iterdir():
        if not file.is_file():
            continue

        if file.suffix.lower() not in EXTENSIONS:
            continue

        group_id = get_group_id(file.name, class_name)

        if group_id is not None:
            groups[group_id].append(file.name)
        else:
            print(f"Khong nhan dien duoc: {file.name}")

    return groups


def check_leakage():
    print("KIEM TRA TRUNG MA GIUA CAC TAP DU LIEU")
    print("=" * 60)

    for class_name in CLASSES:
        print(f"\nLOP: {class_name}")

        groups = {
            dataset: collect_ids(dataset, class_name)
            for dataset in DATASETS
        }

        pairs = [
            ("train", "val"),
            ("train", "test"),
            ("val", "test")
        ]

        for first, second in pairs:
            duplicated_ids = (
                set(groups[first]) & set(groups[second])
            )

            print(
                f"{first.upper()} - {second.upper()}: "
                f"{len(duplicated_ids)} ma trung"
            )

            if duplicated_ids:
                examples = sorted(duplicated_ids)[:5]
                print(f"Vi du: {examples}")


if __name__ == "__main__":
    check_leakage()
