
from pathlib import Path
import hashlib
import csv
import re

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "chest_xray"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

CLASSES = {
    "NORMAL": 0,
    "PNEUMONIA": 1
}

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def calculate_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def get_group_id(filename, class_name):
    if class_name == "PNEUMONIA":
        match = re.search(
            r"person(\d+)_", filename, re.IGNORECASE
        )

        if match:
            return f"PNEUMONIA_person{match.group(1)}"

    elif class_name == "NORMAL":
        match = re.search(
            r"(IM-\d+)-", filename, re.IGNORECASE
        )

        if match:
            return f"NORMAL_{match.group(1).upper()}"

    return None


def prepare_train():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    seen_hashes = set()

    duplicates = 0
    unknown_groups = 0

    for class_name, label in CLASSES.items():
        folder = DATA_DIR / "train" / class_name

        for file in sorted(folder.iterdir()):
            if not file.is_file():
                continue

            if file.suffix.lower() not in EXTENSIONS:
                continue

            file_hash = calculate_hash(file)

            # Bo qua tep anh co noi dung da xuat hien
            if file_hash in seen_hashes:
                duplicates += 1
                continue

            seen_hashes.add(file_hash)

            group_id = get_group_id(file.name, class_name)

            if group_id is None:
                unknown_groups += 1
                group_id = f"UNKNOWN_{file_hash}"

            rows.append({
                "filepath": str(file.relative_to(PROJECT_DIR)),
                "filename": file.name,
                "label": label,
                "class_name": class_name,
                "group_id": group_id,
                "sha256": file_hash
            })

    output_file = OUTPUT_DIR / "train_unique.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filepath",
                "filename",
                "label",
                "class_name",
                "group_id",
                "sha256"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    print("CHUAN BI DANH SACH ANH TRAIN")
    print("=" * 50)

    print(f"So anh Train ban dau: {len(rows) + duplicates}")
    print(f"So anh trung bo qua: {duplicates}")
    print(f"So anh duy nhat: {len(rows)}")
    print(f"So anh khong co ma nhom: {unknown_groups}")

    for class_name in CLASSES:
        count = sum(
            row["class_name"] == class_name
            for row in rows
        )

        print(f"{class_name}: {count} anh")

    print(f"\nDa luu: {output_file}")


if __name__ == "__main__":
    prepare_train()
