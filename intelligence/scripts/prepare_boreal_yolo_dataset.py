from pathlib import Path
import csv
import json
import os
import shutil

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "intelligence" / "data" / "raw"
    / "drone_datasets" / "boreal_subset_a" / "extracted"
    / "Boreal-Forest-Fire" / "Boreal-Forest-Fire-Subset-A"
)

PACKAGE = (
    ROOT / "intelligence" / "data" / "processed"
    / "drone_datasets" / "boreal_subset_a"
)

MANIFEST = PACKAGE / "boreal_group_split_manifest.csv"
OUTPUT = PACKAGE / "yolo_dataset"

EXPECTED = {
    "train": 3342,
    "validation": 841,
    "test": 766,
}

if OUTPUT.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT}\n"
        "Do not overwrite it. Inspect it before continuing."
    )

if not MANIFEST.is_file():
    raise FileNotFoundError(MANIFEST)

with MANIFEST.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

if len(rows) != sum(EXPECTED.values()):
    raise RuntimeError("Manifest image count does not match expected total.")

# Ensure source and output are on the same volume for hard links.
if SOURCE.drive.lower() != ROOT.drive.lower():
    raise RuntimeError(
        "Source and output are not on the same drive. "
        "Hard links cannot be used."
    )

# Detect duplicate image basenames before creating any files.
names = [Path(row["image_path"]).name for row in rows]
if len(names) != len(set(names)):
    raise RuntimeError(
        "Duplicate image filenames detected. "
        "Stop before preparing YOLO folders."
    )

for split, expected_count in EXPECTED.items():
    count = sum(row["split"] == split for row in rows)
    if count != expected_count:
        raise RuntimeError(
            f"{split}: manifest has {count}, expected {expected_count}"
        )

# Create YOLO directory structure.
for split in EXPECTED:
    (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT / "labels" / split).mkdir(parents=True, exist_ok=True)

stats = {
    split: {
        "images": 0,
        "positive": 0,
        "negative": 0,
        "boxes": 0,
        "hardlinks": 0,
        "labels": 0,
    }
    for split in EXPECTED
}

for index, row in enumerate(rows, start=1):
    split = row["split"]

    source_image = ROOT / row["image_path"]
    image_name = source_image.name
    target_image = OUTPUT / "images" / split / image_name
    target_label = OUTPUT / "labels" / split / f"{source_image.stem}.txt"

    if not source_image.is_file():
        raise FileNotFoundError(source_image)

    # Hard-link the original image; do not duplicate image bytes.
    os.link(source_image, target_image)
    stats[split]["hardlinks"] += 1

    if row["image_type"] == "smoke_positive":
        source_label = ROOT / row["label_path"]

        if not source_label.is_file():
            raise FileNotFoundError(source_label)

        shutil.copy2(source_label, target_label)

        lines = [
            line.strip()
            for line in source_label.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        if len(lines) != int(row["bounding_boxes"]):
            raise RuntimeError(
                f"Box count mismatch for {source_label}"
            )

        for line in lines:
            parts = line.split()

            if len(parts) != 5:
                raise ValueError(
                    f"Invalid YOLO row in {source_label}: {line}"
                )

            class_id = int(parts[0])
            coords = [float(value) for value in parts[1:]]

            if class_id != 0:
                raise ValueError(
                    f"Unexpected class ID {class_id} in {source_label}"
                )

            if not all(0.0 <= value <= 1.0 for value in coords):
                raise ValueError(
                    f"Coordinates outside [0,1] in {source_label}"
                )

        stats[split]["positive"] += 1
        stats[split]["boxes"] += len(lines)

    elif row["image_type"] == "empty_negative":
        # Empty YOLO label file means no smoke objects in the image.
        target_label.write_text("", encoding="utf-8")
        stats[split]["negative"] += 1

    else:
        raise ValueError(f"Unknown image type: {row['image_type']}")

    stats[split]["images"] += 1
    stats[split]["labels"] += 1

    if index % 500 == 0:
        print(f"Prepared {index}/{len(rows)} images")

# Write dataset YAML using an absolute path.
yaml_path = OUTPUT / "boreal_smoke.yaml"

yaml_text = (
    "# Boreal Forest Fire Subset A - smoke object detection\n"
    f"path: {OUTPUT.as_posix()}\n"
    "train: images/train\n"
    "val: images/validation\n"
    "test: images/test\n"
    "nc: 1\n"
    "names:\n"
    "  0: smoke\n"
)

yaml_path.write_text(yaml_text, encoding="utf-8")

# Final structural and hard-link validation.
checks = {}

for split, expected_count in EXPECTED.items():
    image_files = list((OUTPUT / "images" / split).glob("*.jpg"))
    label_files = list((OUTPUT / "labels" / split).glob("*.txt"))

    checks[f"{split}_image_count"] = len(image_files) == expected_count
    checks[f"{split}_label_count"] = len(label_files) == expected_count

    checks[f"{split}_hardlinks"] = all(
        os.path.samefile(
            ROOT / row["image_path"],
            OUTPUT / "images" / split / Path(row["image_path"]).name,
        )
        for row in rows
        if row["split"] == split
    )

    checks[f"{split}_positive_negative"] = (
        stats[split]["positive"] > 0
        and stats[split]["negative"] > 0
    )

checks["total_boxes"] = sum(
    value["boxes"] for value in stats.values()
) == 4862

checks["yaml_exists"] = yaml_path.is_file()

report = {
    "dataset": "Boreal Forest Fire Subset A",
    "task": "UAV RGB smoke object detection",
    "class_mapping": {"0": "smoke"},
    "image_storage": "NTFS hard links to extracted source images",
    "original_images_duplicated": False,
    "total_images": len(rows),
    "total_boxes": sum(value["boxes"] for value in stats.values()),
    "splits": stats,
    "checks": checks,
}

report_path = OUTPUT / "yolo_dataset_validation.json"
report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\nBOREAL YOLO DATASET PREPARATION")
print("--------------------------------")
print(f"Output: {OUTPUT}")
print(f"Dataset YAML: {yaml_path}")

for split, values in stats.items():
    print(f"\n{split.upper()}")
    for key, value in values.items():
        print(f"{key}: {value}")

print("\nVALIDATION")
for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

if not all(checks.values()):
    raise SystemExit(
        f"DATASET VALIDATION FAILED. See {report_path}"
    )

print(f"\nValidation report: {report_path}")
print("\nDATASET PREPARATION: PASS")