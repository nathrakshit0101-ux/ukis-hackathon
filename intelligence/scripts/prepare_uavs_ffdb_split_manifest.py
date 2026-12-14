from pathlib import Path
from collections import defaultdict, Counter
from hashlib import sha256
import csv
import json
import re
import xml.etree.ElementTree as ET

ROOT = Path("intelligence/data/raw/drone_datasets/uavs_ffdb/extracted")
OUT = Path("intelligence/data/processed/drone_datasets/uavs_ffdb")
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = {
    "Evening Fire Incident_raw_img": "evening_fire",
    "Evening Forest condition_raw_img": "evening_forest",
    "Pre-Evening Fire Incident_raw_img": "pre_evening_fire",
    "Pre-evening Forest condition_raw_img": "pre_evening_forest",
}

images = []
hash_groups = defaultdict(list)
xml_by_name = {}

for xml_path in ROOT.rglob("*.xml"):
    xml_by_name[xml_path.name.lower()] = xml_path

for folder_name, class_label in CLASSES.items():
    folder_images = [
        p for p in ROOT.rglob("*.png")
        if p.parent.name == folder_name
    ]

    numbered = []
    for path in folder_images:
        match = re.search(r"_(\d+)$", path.stem)
        if not match:
            raise ValueError(f"Filename has no numeric sequence: {path}")
        numbered.append((int(match.group(1)), path))

    numbered.sort(key=lambda item: item[0])

    if not numbered:
        raise ValueError(f"No images found for class: {folder_name}")

    numbers = [n for n, _ in numbered]
    if numbers != list(range(1, max(numbers) + 1)):
        raise ValueError(f"Sequence is not continuous: {folder_name}")

    max_number = max(numbers)
    train_end = int(max_number * 0.70)
    val_end = int(max_number * 0.85)

    for number, path in numbered:
        if number <= train_end:
            split = "train"
        elif number <= val_end:
            split = "validation"
        else:
            split = "test"

        digest = sha256(path.read_bytes()).hexdigest()
        record = {
            "class_folder": folder_name,
            "class_label": class_label,
            "sequence_number": number,
            "split": split,
            "image_path": str(path),
            "sha256": digest,
        }

        xml_name = path.stem.lower() + ".xml"
        xml_path = xml_by_name.get(xml_name)

        record["annotation_path"] = str(xml_path) if xml_path else ""
        record["bounding_box_count"] = 0

        if xml_path:
            tree = ET.parse(xml_path)
            record["bounding_box_count"] = len(
                tree.findall(".//object")
            )

        hash_groups[digest].append(record)
        images.append(record)

# Keep the first sequence occurrence of each exact image.
for digest, group in hash_groups.items():
    group.sort(key=lambda r: (r["class_folder"], r["sequence_number"]))
    canonical = group[0]["image_path"]

    for index, record in enumerate(group):
        record["is_duplicate_copy"] = index > 0
        record["duplicate_of"] = canonical if index > 0 else ""

        record["include_in_classification"] = index == 0
        record["include_in_detection"] = (
            index == 0
            and record["class_label"] in ("evening_fire", "pre_evening_fire")
            and bool(record["annotation_path"])
        )

# Write CSV manifest.
csv_path = OUT / "uavs_ffdb_split_manifest.csv"
fieldnames = [
    "class_folder", "class_label", "sequence_number", "split",
    "image_path", "annotation_path", "bounding_box_count",
    "sha256", "is_duplicate_copy", "duplicate_of",
    "include_in_classification", "include_in_detection",
]

with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(images)

# Summaries and validation.
class_summary = {}
for label in sorted(set(r["class_label"] for r in images)):
    rows = [r for r in images if r["class_label"] == label]
    class_summary[label] = {
        "raw_images": len(rows),
        "unique_images": sum(not r["is_duplicate_copy"] for r in rows),
        "train_unique": sum(
            r["split"] == "train" and not r["is_duplicate_copy"] for r in rows
        ),
        "validation_unique": sum(
            r["split"] == "validation" and not r["is_duplicate_copy"] for r in rows
        ),
        "test_unique": sum(
            r["split"] == "test" and not r["is_duplicate_copy"] for r in rows
        ),
        "exact_duplicate_copies": sum(r["is_duplicate_copy"] for r in rows),
    }

fire_rows = [
    r for r in images
    if r["class_label"] in ("evening_fire", "pre_evening_fire")
]

checks = {
    "raw_image_count_is_1643": len(images) == 1643,
    "unique_image_count_is_1633": len(hash_groups) == 1633,
    "duplicate_copy_count_is_10": sum(
        r["is_duplicate_copy"] for r in images
    ) == 10,
    "all_fire_images_have_xml": all(
        r["annotation_path"] for r in fire_rows
    ),
    "fire_annotation_image_count_is_1145": len(fire_rows) == 1145,
    "fire_box_count_is_1418": sum(
        r["bounding_box_count"] for r in fire_rows
    ) == 1418,
    "all_forest_images_have_no_xml": all(
        not r["annotation_path"]
        for r in images
        if "forest" in r["class_label"]
    ),
    "every_unique_image_has_one_split": all(
        r["split"] in ("train", "validation", "test")
        for r in images
    ),
    "duplicate_copies_excluded_from_training_manifest": all(
        not r["include_in_classification"]
        and not r["include_in_detection"]
        for r in images if r["is_duplicate_copy"]
    ),
}

report = {
    "dataset": "UAVs-FFDB",
    "split_method": "Contiguous filename-sequence split within each class",
    "split_targets": {
        "train": "first 70% of sequence numbers",
        "validation": "next 15% of sequence numbers",
        "test": "final 15% of sequence numbers",
    },
    "duplicate_policy": "Exact duplicate copies excluded from prepared datasets; originals preserved",
    "raw_image_count": len(images),
    "unique_image_count": len(hash_groups),
    "duplicate_copy_count": sum(r["is_duplicate_copy"] for r in images),
    "fire_image_count": len(fire_rows),
    "fire_annotation_count": sum(r["bounding_box_count"] for r in fire_rows),
    "class_summary": class_summary,
    "validation_checks": checks,
    "validation_status": "PASS" if all(checks.values()) else "FAIL",
    "limitations": [
        "Filename order is used as a sequence proxy; flight/session boundaries are not established.",
        "Contiguous splits reduce adjacent-frame leakage but do not prove flight-independent evaluation.",
        "The dataset was collected in Adana, Turkey and is not local Uttarakhand validation.",
    ],
}

report_path = OUT / "uavs_ffdb_split_validation.json"
report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("UAVs-FFDB SPLIT MANIFEST")
print("------------------------")
print("Raw images:", len(images))
print("Unique images:", len(hash_groups))
print("Duplicate copies excluded:", sum(r["is_duplicate_copy"] for r in images))
print("Fire images:", len(fire_rows))
print("Fire bounding boxes:", sum(r["bounding_box_count"] for r in fire_rows))

for label, summary in class_summary.items():
    print(f"\n{label}:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

print("\nVALIDATION")
for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'}: {name}")

print("\nSTATUS:", report["validation_status"])
print("Manifest:", csv_path)
print("Report:", report_path)

if not all(checks.values()):
    raise SystemExit("Manifest validation failed.")
