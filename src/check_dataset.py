
from pathlib import Path

# Lay duong dan thu muc goc cua du an
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Duong dan den bo du lieu
DATA_DIR = PROJECT_DIR / "data" / "chest_xray"

# Cac tap du lieu va nhan phan loai
DATASETS = ["train", "val", "test"]
CLASSES = ["NORMAL", "PNEUMONIA"]

# Cac dinh dang anh duoc chap nhan
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def count_images(folder):
    """Dem so tep anh trong mot thu muc."""
    if not folder.is_dir():
        print(f"Khong tim thay thu muc: {folder}")
        return 0

    return sum(
        1
        for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    )


def check_dataset():
    print("THONG KE BO DU LIEU X-QUANG PHOI")
    print("=" * 55)

    total_all = 0

    for dataset in DATASETS:
        print(f"\nTAP DU LIEU: {dataset.upper()}")

        counts = {}

        for class_name in CLASSES:
            folder = DATA_DIR / dataset / class_name
            counts[class_name] = count_images(folder)

        total = sum(counts.values())
        total_all += total

        for class_name in CLASSES:
            number = counts[class_name]
            percentage = number / total * 100 if total > 0 else 0

            print(
                f"{class_name}: {number} anh ({percentage:.2f}%)"
            )

        print(f"Tong: {total} anh")

    print("\n" + "=" * 55)
    print(f"TONG SO ANH: {total_all}")


if __name__ == "__main__":
    check_dataset()
