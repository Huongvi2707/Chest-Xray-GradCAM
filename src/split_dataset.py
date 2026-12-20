"""Create reproducible, group-disjoint train and validation manifests."""

import csv
import io
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
TRAIN_ROOT = PROJECT_DIR / "data" / "chest_xray" / "train"
CLASSES = {"NORMAL": "0", "PNEUMONIA": "1"}
EXPECTED_COUNTS = {"NORMAL": 1340, "PNEUMONIA": 3850}
SEED = 42
VALIDATION_FRACTION = 0.20


def read_manifest():
    with (PROCESSED_DIR / "train_unique.csv").open(
        encoding="utf-8-sig", newline=""
    ) as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        required = {"filepath", "filename", "label", "class_name", "group_id", "sha256"}
        if not required.issubset(fields) or len(fields) != len(set(fields)):
            raise ValueError("Invalid manifest columns")
        rows = list(reader)

    groups_by_class = {name: defaultdict(list) for name in CLASSES}
    group_classes = {}
    hashes = set()
    paths = set()

    for line, row in enumerate(rows, start=2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed CSV row at line {line}")
        name = row["class_name"]
        group = row["group_id"]
        digest = row["sha256"].lower()

        if name not in CLASSES or row["label"] != CLASSES[name]:
            raise ValueError(f"Invalid class or label at line {line}")
        if not group or group != group.strip():
            raise ValueError(f"Invalid group_id at line {line}")
        if group_classes.setdefault(group, name) != name:
            raise ValueError(f"Group {group} contains multiple classes")
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or digest in hashes:
            raise ValueError(f"Invalid or duplicate SHA-256 at line {line}")

        path = (PROJECT_DIR / row["filepath"]).resolve()
        class_root = (TRAIN_ROOT / name).resolve()
        if (
            not path.is_relative_to(class_root)
            or path.name != row["filename"]
            or not path.is_file()
            or path in paths
        ):
            raise ValueError(f"Invalid, missing, or duplicate training path at line {line}")

        hashes.add(digest)
        paths.add(path)
        groups_by_class[name][group].append(row)

    counts = Counter(row["class_name"] for row in rows)
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Unexpected class counts: {dict(counts)}")
    return fields, rows, groups_by_class


def select_validation_groups(groups, rng):
    """Find the attainable validation image count closest to 20% for one class."""
    group_ids = sorted(groups)
    rng.shuffle(group_ids)
    total = sum(map(len, groups.values()))
    target = round(total * VALIDATION_FRACTION)

    # Each entry records how its image count was first reached.
    predecessors = {0: None}
    for group in group_ids:
        size = len(groups[group])
        for count in tuple(predecessors):
            predecessors.setdefault(count + size, (count, group))
        if target in predecessors and 0 < target < total:
            break

    candidates = [count for count in predecessors if 0 < count < total]
    if not candidates:
        raise ValueError("Each class needs at least two groups")
    count = min(candidates, key=lambda value: (abs(value - target), value))
    selected = set()
    while count:
        count, group = predecessors[count]
        selected.add(group)
    return selected


def check_overlap(train, val):
    groups = {row["group_id"] for row in train} & {row["group_id"] for row in val}
    hashes = {row["sha256"].lower() for row in train} & {
        row["sha256"].lower() for row in val
    }
    if groups or hashes:
        raise ValueError(f"Split overlap: {len(groups)} groups, {len(hashes)} SHA-256 values")
    print(f"Train/Validation overlap: {len(groups)} group_id, {len(hashes)} SHA-256")


def write_manifests(fields, splits):
    outputs = {}
    for name, rows in splits.items():
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        outputs[PROCESSED_DIR / f"{name}.csv"] = buffer.getvalue().encode("utf-8")

    if any(path.exists() for path in outputs):
        if all(path.is_file() and path.read_bytes() == data for path, data in outputs.items()):
            print("Existing manifests match this split byte for byte.")
            return
        raise FileExistsError("Existing split files differ or are incomplete. No files changed.")

    created = []
    try:
        for path, data in outputs.items():
            with path.open("xb") as output:
                created.append(path)
                output.write(data)
    except BaseException:
        for path in created:
            path.unlink()
        raise


def main():
    fields, rows, groups_by_class = read_manifest()
    rng = random.Random(SEED)
    val_groups = set()
    for groups in groups_by_class.values():
        val_groups.update(select_validation_groups(groups, rng))

    splits = {"train": [], "val": []}
    for row in rows:
        split = "val" if row["group_id"] in val_groups else "train"
        splits[split].append(row)

    check_overlap(splits["train"], splits["val"])
    write_manifests(fields, splits)

    print(f"Seed: {SEED}")
    print(f"Verified {len(rows)} input rows: existing training paths and valid labels.")
    for name, subset in splits.items():
        groups = {row["group_id"] for row in subset}
        counts = Counter(row["class_name"] for row in subset)
        print(f"{name}: {len(subset)} images ({len(subset) / len(rows):.2%}), {len(groups)} groups")
        for class_name in CLASSES:
            count = counts[class_name]
            print(f"  {class_name}: {count} images ({count / len(subset):.2%})")

    print("Limitation: group_id is derived from filenames (or a hash fallback), "
          "not a verified patient identifier. Patient-level separation is unverified.")


if __name__ == "__main__":
    main()
