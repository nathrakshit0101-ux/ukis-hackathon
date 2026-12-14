from pathlib import Path
from collections import defaultdict
import csv
import re
import json

ROOT = Path(__file__).resolve().parents[2]

DATA = (
    ROOT
    / "intelligence"
    / "data"
    / "raw"
    / "drone_datasets"
    / "boreal_subset_a"
    / "extracted"
    / "Boreal-Forest-Fire"
    / "Boreal-Forest-Fire-Subset-A"
)

REPORTS = ROOT / "intelligence" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

BAD_EMPTY_LABELS = {
    "karkkila_DJI_0004_frame132",
    "evoDJI_0001_frame23",
    "ruokolahti_DJI_0087_frame46",
    "ruokolahti_DJI_0087_frame259",
    "ruokolahti_DJI_0087_frame249",
}

FRAME_PATTERN = re.compile(r"^(.*?)(?:_frame\d+)$", re.IGNORECASE)

groups = defaultdict(
    lambda: {
        "source_location": "",
        "positive_images": 0,
        "empty_negative_images": 0,
        "boxes": 0,
    }
)

excluded = 0

# Process smoke-positive images and their YOLO labels.
for location in ["Evo", "Heinola", "Karkkila", "Ruokolahti"]:
    image_dir = DATA / f"{location}-Images"
    label_dir = DATA / f"{location}-Labels"

    for image_path in sorted(image_dir.glob("*.jpg")):
        stem = image_path.stem

        if stem in BAD_EMPTY_LABELS:
            excluded += 1
            continue

        match = FRAME_PATTERN.match(stem)
        video_group = match.group(1) if match else stem

        label_path = label_dir / f"{stem}.txt"

        if not label_path.exists():
            raise FileNotFoundError(
                f"Missing label for image: {image_path}"
            )

        lines = [
            line.strip()
            for line in label_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        if not lines:
            raise ValueError(
                f"Unexpected empty label outside excluded list: {label_path}"
            )

        group = groups[video_group]
        group["source_location"] = location
        group["positive_images"] += 1
        group["boxes"] += len(lines)

# Merge verified negative images into matching source-video groups.
for image_path in sorted((DATA / "Empty-Images").glob("*.jpg")):
    stem = image_path.stem

    match = FRAME_PATTERN.match(stem)
    video_group = match.group(1) if match else stem

    group = groups[video_group]
    group["empty_negative_images"] += 1

# Build a consolidated report.
rows = []

for video_group, values in sorted(groups.items()):
    positive = values["positive_images"]
    negative = values["empty_negative_images"]

    rows.append({
        "video_group": video_group,
        "source_location": values["source_location"] or "Empty-only",
        "positive_images": positive,
        "empty_negative_images": negative,
        "total_images": positive + negative,
        "boxes": values["boxes"],
    })

total_images = sum(row["total_images"] for row in rows)
total_positive = sum(row["positive_images"] for row in rows)
total_negative = sum(row["empty_negative_images"] for row in rows)
total_boxes = sum(row["boxes"] for row in rows)

csv_path = REPORTS / "boreal_video_group_audit.csv"

with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

summary = {
    "video_groups": len(rows),
    "images_included": total_images,
    "positive_images": total_positive,
    "verified_empty_negative_images": total_negative,
    "bounding_boxes": total_boxes,
    "problematic_smoke_images_excluded": excluded,
    "grouping_rule": "Source video name; Empty images merged into matching video groups",
}

json_path = REPORTS / "boreal_video_group_audit_validation.json"
json_path.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("BOREAL CONSOLIDATED VIDEO GROUP AUDIT")
print("-------------------------------------")
print(f"Unique source-video groups: {len(rows)}")
print(f"Images included: {total_images}")
print(f"Smoke-positive images: {total_positive}")
print(f"Verified empty negatives: {total_negative}")
print(f"Bounding boxes: {total_boxes}")
print(f"Problematic smoke images excluded: {excluded}")

print("\nGROUPS")
for row in sorted(rows, key=lambda r: r["total_images"], reverse=True):
    print(
        f'{row["video_group"]}: '
        f'total={row["total_images"]}, '
        f'positive={row["positive_images"]}, '
        f'negative={row["empty_negative_images"]}, '
        f'boxes={row["boxes"]}'
    )

checks = {
    "images": total_images == 4949,
    "positive_images": total_positive == 4693,
    "empty_negatives": total_negative == 256,
    "boxes": total_boxes == 4862,
    "excluded": excluded == 5,
}

print("\nVALIDATION")
for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

print(f"\nCSV: {csv_path}")
print(f"Validation JSON: {json_path}")

if not all(checks.values()):
    raise SystemExit("AUDIT FAILED: investigate before creating dataset splits.")

print("\nAUDIT: PASS")