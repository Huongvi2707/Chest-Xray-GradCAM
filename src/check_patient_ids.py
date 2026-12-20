
from pathlib import Path
from collections import Counter
import re

# Xac dinh duong dan du an
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "chest_xray" / "train"

# Dinh dang anh hop le
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ==========================================
# CAU 1: KIEM TRA MA BENH NHAN PNEUMONIA
# ==========================================

def check_pneumonia():
    folder = DATA_DIR / "PNEUMONIA"

    patient_ids = []
    unknown_files = []

    for file in folder.iterdir():
        if not file.is_file():
            continue

        if file.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        # Lay ma person tu ten anh
        match = re.match(r"person(\d+)_", file.name, re.IGNORECASE)

        if match:
            patient_ids.append(match.group(1))
        else:
            unknown_files.append(file.name)

    counts = Counter(patient_ids)

    repeated = {
        patient: count
        for patient, count in counts.items()
        if count > 1
    }

    print("\nKIEM TRA MA BENH NHAN - PNEUMONIA")
    print("=" * 50)

    print(f"Tong so anh co ma person: {len(patient_ids)}")
    print(f"So ma person khac nhau: {len(counts)}")
    print(f"So ma xuat hien nhieu lan: {len(repeated)}")
    print(f"So anh khong nhan dien duoc ma: {len(unknown_files)}")

    print("\n10 MA XUAT HIEN NHIEU NHAT:")

    for patient, count in counts.most_common(10):
        print(f"person{patient}: {count} anh")

    if unknown_files:
        print("\nVi du ten file khong nhan dien duoc:")
        for name in unknown_files[:10]:
            print(name)


# ==========================================
# CAU 2: KIEM TRA MA ANH NORMAL
# ==========================================

def check_normal():
    folder = DATA_DIR / "NORMAL"

    image_ids = []
    unknown_files = []

    for file in folder.iterdir():
        if not file.is_file():
            continue

        if file.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        # Lay tien to IM-xxxx tu ten anh
        match = re.search(r"(IM-\d+)-", file.name, re.IGNORECASE)

        if match:
            image_ids.append(match.group(1).upper())
        else:
            unknown_files.append(file.name)

    counts = Counter(image_ids)

    repeated = {
        image_id: count
        for image_id, count in counts.items()
        if count > 1
    }

    print("\nKIEM TRA MA ANH - NORMAL")
    print("=" * 50)

    print(f"Tong so anh co ma IM: {len(image_ids)}")
    print(f"So ma IM khac nhau: {len(counts)}")
    print(f"So ma IM xuat hien nhieu lan: {len(repeated)}")
    print(f"So anh khong nhan dien duoc ma: {len(unknown_files)}")

    print("\n10 MA XUAT HIEN NHIEU NHAT:")

    for image_id, count in counts.most_common(10):
        print(f"{image_id}: {count} anh")

    if unknown_files:
        print("\nVi du ten file khong nhan dien duoc:")
        for name in unknown_files[:10]:
            print(name)


# ==========================================
# CHUONG TRINH CHINH
# ==========================================

if __name__ == "__main__":
    check_pneumonia()
    check_normal()
