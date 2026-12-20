
from pathlib import Path
from collections import defaultdict
import hashlib

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "chest_xray"

SPLITS = ["train", "val", "test"]
CLASSES = ["NORMAL", "PNEUMONIA"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def calculate_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


def collect_hashes(split):
    hashes = defaultdict(list)

    for class_name in CLASSES:
        folder = DATA_DIR / split / class_name

        if not folder.is_dir():
            print(f"Khong tim thay thu muc: {folder}")
            continue

        for file in folder.iterdir():
            if file.is_file() and file.suffix.lower() in EXTENSIONS:
                file_hash = calculate_hash(file)
                hashes[file_hash].append(
                    (class_name, file.name)
                )

    return hashes


def main():
    print("KIEM TRA ANH TRUNG NHAU BANG SHA-256")
    print("=" * 55)

    results = {}

    for split in SPLITS:
        results[split] = collect_hashes(split)
        total = sum(len(v) for v in results[split].values())

        print(
            f"{split.upper()}: {total} anh, "
            f"{len(results[split])} ma hash khac nhau"
        )


    print("\nKIEM TRA ANH TRUNG TRONG TUNG TAP:")

    for split in SPLITS:
        duplicate_groups = {
            file_hash: files
            for file_hash, files in results[split].items()
            if len(files) > 1
        }

        duplicate_extra = sum(
            len(files) - 1
            for files in duplicate_groups.values()
        )

        print(f"\n{split.upper()}:")
        print(f"So nhom anh trung: {len(duplicate_groups)}")
        print(f"So tep du do trung: {duplicate_extra}")

        for files in list(duplicate_groups.values())[:5]:
            print("Nhom anh trung:")
            for class_name, filename in files:
                print(f"  {class_name}/{filename}")


    pairs = [
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ]

    print("\nKET QUA KIEM TRA TRUNG NOI DUNG:")

    for first, second in pairs:
        duplicates = (
            set(results[first]) & set(results[second])
        )

        print(
            f"\n{first.upper()} - {second.upper()}: "
            f"{len(duplicates)} ma hash trung"
        )

        for file_hash in sorted(duplicates)[:5]:
            print("  ", results[first][file_hash][0])
            print("  ", results[second][file_hash][0])


if __name__ == "__main__":
    main()
