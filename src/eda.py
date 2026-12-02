import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from src.features import IMAGE_EXTENSIONS, image_paths

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bottle"
REPORTS = ROOT / "reports"
SPLITS = ("train", "test", "ground_truth")


def inspect_image(path: Path) -> dict:
    record = {
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "valid": True,
    }
    try:
        with Image.open(path) as image:
            record["format"] = image.format
            record["mode"] = image.mode
            record["width"], record["height"] = image.size
            image.verify()
    except Exception as error:
        record["valid"] = False
        record["error"] = str(error)
    return record


def main() -> None:
    records = []
    category_counts = {}
    split_records = defaultdict(list)

    for split in SPLITS:
        split_dir = DATA / split
        category_counts[split] = {}
        if not split_dir.exists():
            continue
        categories = sorted(path for path in split_dir.iterdir() if path.is_dir())
        for category_dir in categories:
            paths = image_paths(category_dir)
            category_counts[split][category_dir.name] = len(paths)
            for path in paths:
                record = inspect_image(path)
                records.append(record)
                split_records[split].append(record)

    hash_paths = defaultdict(list)
    for record in records:
        if record["valid"]:
            hash_paths[record["sha256"]].append(record["path"])
    duplicate_groups = [paths for paths in hash_paths.values() if len(paths) > 1]
    corrupt = [record for record in records if not record["valid"]]

    size_outliers = {}
    for split, split_items in split_records.items():
        sizes = [item["bytes"] for item in split_items if item["valid"]]
        if len(sizes) < 4:
            size_outliers[split] = []
            continue
        ordered = sorted(sizes)
        q1 = ordered[len(ordered) // 4]
        q3 = ordered[(3 * len(ordered)) // 4]
        spread = q3 - q1
        low, high = q1 - 1.5 * spread, q3 + 1.5 * spread
        size_outliers[split] = [
            {"path": item["path"], "bytes": item["bytes"]}
            for item in split_items
            if item["valid"] and not (low <= item["bytes"] <= high)
        ]

    dimensions = Counter(
        f"{item['width']}x{item['height']}"
        for item in records
        if item["valid"]
    )
    summary = {
        "dataset_root": "data/bottle",
        "category_counts": category_counts,
        "total_images_checked": len(records),
        "valid_images": len(records) - len(corrupt),
        "corrupt_images": corrupt,
        "exact_duplicate_groups": duplicate_groups,
        "exact_duplicate_extra_files": sum(len(group) - 1 for group in duplicate_groups),
        "dimension_counts": dict(dimensions),
        "file_size_iqr_outliers": size_outliers,
        "notes": [
            "The training split contains normal images only; defect examples occur in test folders.",
            "Ground-truth masks exist only for defective test categories.",
            "File-size IQR flags are review prompts, not proof of bad data.",
            "Image labels in this MVP come from the test folder names; masks are not used for image-level labels.",
        ],
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "eda_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    lines = [
        "# Bottle Dataset: Data Quality and EDA",
        "",
        "## Source and license",
        "",
        "MVTec AD Bottle category. The supplied dataset notice cites Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger, ",
        "\"A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,\" CVPR 2019. The bundled license is CC BY-NC-SA 4.0; commercial use requires permission from MVTec Software GmbH. See `data/bottle/readme.txt` and `data/bottle/license.txt`.",
        "",
        "## Category counts",
        "",
        "| Split | Category | Images |",
        "|---|---|---:|",
    ]
    for split, categories in category_counts.items():
        for category, count in categories.items():
            lines.append(f"| {split} | {category} | {count} |")

    lines.extend(
        [
            "",
            "## Quality checks",
            "",
            f"- Images inspected: {summary['total_images_checked']}",
            f"- Images that opened and passed Pillow verification: {summary['valid_images']}",
            f"- Corrupt/unreadable images: {len(corrupt)}",
            f"- Exact duplicate groups: {len(duplicate_groups)} (extra duplicate files: {summary['exact_duplicate_extra_files']})",
            f"- Image dimensions found: {', '.join(f'{size} ({count})' for size, count in dimensions.items()) or 'none'}",
            "- File-size outliers use the 1.5×IQR rule within each split. They are flagged for review, not removed automatically.",
        ]
    )
    for split, items in size_outliers.items():
        lines.append(f"- {split} file-size outliers: {len(items)}")

    lines.extend(
        [
            "",
            "## Findings and gaps",
            "",
            "- Training data contains good bottles only, matching one-class anomaly detection.",
            "- Labeled defective examples and masks are supplied in the test folders; this benchmark does not provide a separate labeled validation folder.",
            "- This project creates a deterministic validation/holdout split from the supplied test folders. The holdout subset remains unused for threshold selection.",
            "- The dataset is a small, controlled benchmark. Camera, lighting, line speed, and real factory prevalence are not represented well enough to claim production performance.",
            "- No image records are removed by this script. Investigate any corrupt image or flagged file-size outlier before changing the data.",
            "",
            "Full machine-readable counts and file-level flags are in `reports/eda_summary.json`.",
            "",
        ]
    )
    (REPORTS / "eda_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Inspected {summary['total_images_checked']} images.")
    print(f"Corrupt/unreadable: {len(corrupt)}")
    print(f"Exact duplicate groups: {len(duplicate_groups)}")
    print(f"Saved {REPORTS / 'eda_report.md'} and {REPORTS / 'eda_summary.json'}")


if __name__ == "__main__":
    main()
