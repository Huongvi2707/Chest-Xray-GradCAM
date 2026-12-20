"""Analyze saved Test predictions without running model inference."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps, ImageStat

from ml.dataset import PROJECT_ROOT
from ml.evaluate import CHECKPOINT, TEST_ROOT
from ml.preprocessing import IMAGE_SIZE
from src.prepare_dataset import calculate_hash, get_group_id

RUNS = PROJECT_ROOT / "runs"
OUTPUT = RUNS / "error-analysis"
FEATURES = ("width", "height", "aspect_ratio", "padding_fraction", "brightness", "contrast")
OUTCOMES = {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def image_features(path):
    with Image.open(path) as image, image.convert("L") as grayscale:
        width, height = image.size
        # Match the dimensions selected by ImageOps.pad via ImageOps.contain.
        with ImageOps.contain(grayscale, (IMAGE_SIZE, IMAGE_SIZE),
                              method=Image.Resampling.BILINEAR) as fitted:
            padding = 1 - fitted.width * fitted.height / IMAGE_SIZE**2
        stats = ImageStat.Stat(grayscale)
    return dict(zip(FEATURES, (width, height, width / height, padding,
                              stats.mean[0], stats.stddev[0])))


def load_data():
    source = RUNS / "test-evaluation"
    report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    if calculate_hash(CHECKPOINT) != report["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the one used for the Test report.")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    epoch = min(checkpoint["history"], key=lambda row: row["val"]["loss"])
    if epoch["val"]["loss"] != checkpoint["best_loss"] or report["threshold"] != 0.5:
        raise ValueError("Checkpoint history or reported threshold differs from expected protocol.")

    groups = defaultdict(list)
    validation = []
    for split in ("train", "val"):
        manifest = PROJECT_ROOT / "data" / "processed" / f"{split}.csv"
        if calculate_hash(manifest) != checkpoint["manifest_hashes"][split]:
            raise ValueError(f"Manifest mismatch: {manifest}")
        for row in read_csv(manifest):
            path = PROJECT_ROOT.joinpath(*PureWindowsPath(row["filepath"]).parts)
            groups[row["group_id"]].append((split, path.name))
            if split == "val":
                validation.append({"class_name": row["class_name"], **image_features(path)})

    test = []
    for row in read_csv(source / "predictions.csv"):
        path = PROJECT_ROOT / row["filepath"]
        score = float(row["p_pneumonia"])
        label, prediction = int(row["label"]), int(row["prediction"])
        if (not path.resolve().is_relative_to(TEST_ROOT.resolve()) or not 0 <= score <= 1
                or prediction != int(score >= report["threshold"])
                or path.parent.name != row["class_name"]
                or ("NORMAL", "PNEUMONIA")[label] != row["class_name"]):
            raise ValueError(f"Invalid saved prediction: {path}")
        group = get_group_id(path.name, row["class_name"])
        matches = groups.get(group, [])
        test.append({
            **row, "p_pneumonia": score, "outcome": OUTCOMES[label, prediction],
            "group_id": group or "", "matching_splits": "|".join(sorted({s for s, _ in matches})),
            "matching_development_filenames": "|".join(sorted({n for _, n in matches})),
            "same_basename": any(name.casefold() == path.name.casefold() for _, name in matches),
            **image_features(path),
        })
    counts = Counter(row["outcome"] for row in test)
    if (len({row["filepath"] for row in test}) != report["image_count"]
            or len(test) != report["image_count"]
            or counts != {key.upper(): report["metrics"][key] for key in ("tp", "tn", "fp", "fn")}):
        raise ValueError("Saved predictions do not reproduce the evaluation report.")
    reported_groups = {
        row["filepath"] for row in report["audit"]["matches"] if row["filename_group_matches"]
    }
    if reported_groups != {row["filepath"] for row in test if row["matching_splits"]}:
        raise ValueError("Filename group audit differs from the evaluation report.")
    return test, validation, report, epoch


def summarize(rows, key):
    values = [row[key] for row in rows]
    return np.quantile(values, [0, .25, .5, .75, 1]).tolist()


def save_plot(fig, name):
    fig.savefig(OUTPUT / name, dpi=155, bbox_inches="tight")
    plt.close(fig)


def make_plots(test, outcomes):
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in ("NORMAL", "PNEUMONIA"):
        scores = [row["p_pneumonia"] for row in test if row["class_name"] == name]
        ax.hist(scores, bins=np.linspace(0, 1, 21), weights=np.full(len(scores), 100 / len(scores)),
                alpha=.55, label=f"{name} (n={len(scores)})")
    ax.axvline(.5, color="black", linestyle="--", label="Threshold 0.5")
    ax.set(xlabel="P(PNEUMONIA)", ylabel="% within true class", xlim=(0, 1))
    ax.legend()
    save_plot(fig, "probability_histogram.png")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for ax, key in zip(axes.flat, FEATURES):
        ax.boxplot([[row[key] for row in subset] for subset in outcomes.values()])
        ax.set_xticks(range(1, len(outcomes) + 1), list(outcomes))
        ax.set_title(key)
    save_plot(fig, "features_by_outcome.png")

    selected = []
    fig, axes = plt.subplots(4, 3, figsize=(11, 12), constrained_layout=True)
    for row_axes, (name, subset) in zip(axes, outcomes.items()):
        ordered = sorted(subset, key=lambda row: (row["p_pneumonia"], row["filepath"]))
        indices = sorted({0, len(ordered) // 2, len(ordered) - 1})
        for ax in row_axes:
            ax.axis("off")
        for ax, index in zip(row_axes, indices):
            row = ordered[index]
            path = PROJECT_ROOT / row["filepath"]
            with Image.open(path) as image, image.convert("L") as preview:
                preview.thumbnail((420, 420))
                ax.imshow(np.asarray(preview), cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{name} | {row['class_name']} | p={row['p_pneumonia']:.4f}\n{path.name}", fontsize=9)
            selected.append({"filepath": row["filepath"], "outcome": name,
                             "rank_by_probability": index + 1, "p_pneumonia": row["p_pneumonia"]})
    save_plot(fig, "representative_images.png")
    return selected


def write_csv(name, rows):
    with (OUTPUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(test, validation, report, epoch, outcomes):
    actual = report["metrics"]
    val = epoch["val"]
    matches = [row for row in test if row["matching_splits"]]
    same = [row for row in matches if row["same_basename"]]
    normal_fp = outcomes["FP"]
    fn = outcomes["FN"][0]
    strata = {name: [row for row in test if row["class_name"] == name]
              for name in ("NORMAL", "PNEUMONIA")}

    lines = [
        "# Phân tích sai số ResNet18", "",
        "Phân tích dùng score đã lưu từ best.pt, ngưỡng 0,5 và lớp dương PNEUMONIA.",
        f"Validation lấy từ epoch {epoch['epoch']} của checkpoint (Validation Loss thấp nhất).", "",
        "| Chỉ số | Validation | Test | Chênh lệch Test − Validation |",
        "|---|---:|---:|---:|",
    ]
    for key in ("accuracy", "sensitivity", "specificity"):
        lines.append(f"| {key} | {val[key]:.2%} | {actual[key]:.2%} | {(actual[key]-val[key])*100:+.2f} điểm % |")
    lines += [
        "",
        f"FP chiếm {len(normal_fp)}/{actual['fp']+actual['fn']} lỗi Test. Phần lớn mức giảm nằm ở Specificity.",
        "Cả hai tập dùng pipeline tiền xử lý đã ghi trong checkpoint. Các thống kê ảnh dưới đây mang tính mô tả.", "",
        "## Xác suất PNEUMONIA", "",
        "| Nhóm | n | Min | P25 | Median | P75 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, rows in {**strata, **outcomes}.items():
        quantiles = " | ".join(f"{x:.5f}" for x in summarize(rows, "p_pneumonia"))
        lines.append(f"| {name} | {len(rows)} | {quantiles} |")
    lines += [
        "",
        f"FP có {sum(row['p_pneumonia'] >= .9 for row in normal_fp)} ảnh với p ≥ 0,9. "
        "Mốc 0,9 chỉ mô tả FP có score cao.",
        f"FN duy nhất là `{fn['filepath']}`, p={fn['p_pneumonia']:.6f}. "
        + ", ".join(f"{key}={fn[key]:.3f}" for key in FEATURES) + ".", "",
        "## Đặc trưng ảnh", "",
        "Bảng ghi median [P25, P75]. Độ sáng là trung bình grayscale 0–255 trên ảnh gốc, "
        "độ tương phản là độ lệch chuẩn grayscale. Padding là tỷ phần ô 224×224 do phép đệm tạo ra.", "",
        "| Nhóm | n | " + " | ".join(FEATURES) + " |",
        "|---|---:|" + "---:|" * len(FEATURES),
    ]
    for label, rows in (
        *outcomes.items(),
        *((f"{split} {name}", subset) for name in strata for split, subset in (
            ("Validation", [r for r in validation if r["class_name"] == name]), ("Test", strata[name])
        )),
    ):
        cells = []
        for key in FEATURES:
            _, q1, median, q3, _ = summarize(rows, key)
            cells.append(f"{median:.3f} [{q1:.3f}, {q3:.3f}]")
        lines.append(f"| {label} | {len(rows)} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "So sánh FP với TN trong lớp NORMAL và FN với TP trong lớp PNEUMONIA. "
        "Chỉ có một FN nên không thể suy rộng đặc trưng nhóm FN. "
        "Các phân bố mô tả có thể gợi ý khác biệt giữa tập hoặc liên hệ với sai số. "
        "Chưa có kiểm soát yếu tố nhiễu để quy kết lỗi cho padding, độ sáng, độ tương phản hoặc dataset shift.", "",
        "## Kiểm tra nhóm tên tệp", "",
        f"{len(matches)} ảnh Test khớp khóa tên tệp, thuộc {len({r['group_id'] for r in matches})} nhóm. "
        f"{len(same)} ảnh trong số đó có ít nhất một basename giống hệt (không phân biệt hoa thường). "
        f"SHA-256 khớp Train/Validation: {report['audit']['exact_duplicate_test_images']}.", "",
        "| Lớp | Ảnh Test khớp nhóm | Nhóm phân biệt | Cùng basename |",
        "|---|---:|---:|---:|",
    ]
    for name in ("NORMAL", "PNEUMONIA"):
        subset = [r for r in matches if r["class_name"] == name]
        lines.append(f"| {name} | {len(subset)} | {len({r['group_id'] for r in subset})} | {sum(r['same_basename'] for r in subset)} |")
    lines += [
        "",
        "NORMAL giữ phần `IM-<số>` và bỏ hậu tố. PNEUMONIA giữ `person<số>` và bỏ phần sau dấu gạch dưới "
        "(ví dụ loại virus/bacteria và chỉ số ảnh). Các phần bị bỏ khiến những tên tệp khác nhau có thể cùng khóa. "
        "Khóa có thể được tái sử dụng theo quy ước của bộ dữ liệu. Không có ánh xạ bệnh nhân để phân biệt tái sử dụng mã với cùng bệnh nhân.",
        "SHA-256 chỉ đối chiếu byte, nên ảnh mã hóa lại vẫn có thể khác hash. Tính độc lập theo bệnh nhân chưa được xác lập.", "",
        "Ảnh đại diện được chọn theo score thấp nhất, giữa và cao nhất trong mỗi nhóm. Đây là minh họa định tính, không xác nhận nguyên nhân lâm sàng.", "",
        f"Môi trường đánh giá gốc: Python {report['environment']['python']}, "
        f"PyTorch {report['environment']['pytorch']}, {report['environment']['device']}.",
    ]
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    test, validation, report, epoch = load_data()
    outcomes = {key: [row for row in test if row["outcome"] == key] for key in ("TP", "TN", "FP", "FN")}
    OUTPUT.mkdir()
    selected = make_plots(test, outcomes)
    write_csv("test_image_analysis.csv", test)
    write_csv("representative_images.csv", selected)
    write_report(test, validation, report, epoch, outcomes)
    print(f"Analyzed {len(test)} Test and {len(validation)} Validation images; wrote {OUTPUT}")


if __name__ == "__main__":
    main()
