from pathlib import Path
from collections import defaultdict
import csv
import json

from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]

DATA = (
    ROOT / "intelligence" / "data" / "raw"
    / "drone_datasets" / "boreal_subset_a" / "extracted"
    / "Boreal-Forest-Fire" / "Boreal-Forest-Fire-Subset-A"
)

REPORTS = ROOT / "intelligence" / "reports"
OUTPUT = ROOT / "intelligence" / "data" / "processed" / "drone_datasets" / "boreal_subset_a"

OUTPUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

AUDIT = REPORTS / "boreal_video_group_audit.csv"

BAD_EMPTY_LABELS = {
    "karkkila_DJI_0004_frame132",
    "evoDJI_0001_frame23",
    "ruokolahti_DJI_0087_frame46",
    "ruokolahti_DJI_0087_frame259",
    "ruokolahti_DJI_0087_frame249",
}

SEED = 42
CANDIDATES = 3000

# ---------------------------------------------------------
# Load the validated source-video inventory.
# ---------------------------------------------------------

with AUDIT.open("r", encoding="utf-8-sig", newline="") as f:
    audit_rows = list(csv.DictReader(f))

group_stats = {}

for row in audit_rows:
    name = row["video_group"]
    group_stats[name] = {
        "total": int(row["total_images"]),
        "positive": int(row["positive_images"]),
        "negative": int(row["empty_negative_images"]),
        "boxes": int(row["boxes"]),
    }

group_names = sorted(group_stats)

if len(group_names) != 31:
    raise RuntimeError(f"Expected 31 groups, found {len(group_names)}")

# ---------------------------------------------------------
# Find a balanced group-level split.
# ---------------------------------------------------------

groups_array = group_names

total_images = sum(v["total"] for v in group_stats.values())
total_positive = sum(v["positive"] for v in group_stats.values())
total_negative = sum(v["negative"] for v in group_stats.values())
total_boxes = sum(v["boxes"] for v in group_stats.values())

targets = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}

best_assignment = None
best_score = float("inf")

outer = GroupShuffleSplit(
    n_splits=CANDIDATES,
    test_size=0.15,
    random_state=SEED,
)

for candidate_number, (trainval_idx, test_idx) in enumerate(
    outer.split(groups_array, groups=groups_array)
):
    trainval_groups = [groups_array[i] for i in trainval_idx]
    test_groups = [groups_array[i] for i in test_idx]

    inner = GroupShuffleSplit(
        n_splits=1,
        test_size=0.1764705882,
        random_state=SEED + candidate_number + 1,
    )

    train_idx, val_idx = next(
        inner.split(trainval_groups, groups=trainval_groups)
    )

    assignment = {
        "train": [trainval_groups[i] for i in train_idx],
        "validation": [trainval_groups[i] for i in val_idx],
        "test": test_groups,
    }

    stats = {}

    for split, names in assignment.items():
        stats[split] = {
            "groups": len(names),
            "images": sum(group_stats[n]["total"] for n in names),
            "positive": sum(group_stats[n]["positive"] for n in names),
            "negative": sum(group_stats[n]["negative"] for n in names),
            "boxes": sum(group_stats[n]["boxes"] for n in names),
        }

    # Every split must contain both smoke-positive and verified
    # empty-negative images.
    if any(
        stats[s]["positive"] == 0 or stats[s]["negative"] == 0
        for s in targets
    ):
        continue

    score = 0.0

    for split, fraction in targets.items():
        expected_images = total_images * fraction
        expected_negative = total_negative * fraction
        expected_boxes = total_boxes * fraction

        score += (
            (stats[split]["images"] - expected_images)
            / expected_images
        ) ** 2

        score += 2.0 * (
            (stats[split]["negative"] - expected_negative)
            / max(expected_negative, 1)
        ) ** 2

        score += 0.25 * (
            (stats[split]["boxes"] - expected_boxes)
            / max(expected_boxes, 1)
        ) ** 2

    if score < best_score:
        best_score = score
        best_assignment = assignment

if best_assignment is None:
    raise RuntimeError(
        "No valid split found with positive and negative images "
        "in every split."
    )

group_to_split = {
    group: split
    for split, names in best_assignment.items()
    for group in names
}

# ---------------------------------------------------------
# Build one row per image. Do not copy image files yet.
# ---------------------------------------------------------

image_rows = []

def add_image(image_path, group, label_path, image_type):
    if group not in group_to_split:
        raise RuntimeError(f"Unknown video group: {group}")

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if label_path is not None and not label_path.exists():
        raise FileNotFoundError(label_path)

    if image_type == "smoke_positive":
        lines = [
            line.strip()
            for line in label_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        if not lines:
            raise RuntimeError(f"Unexpected empty label: {label_path}")

        box_count = len(lines)
        class_name = "smoke"
        label_relative = str(label_path.relative_to(ROOT))
    else:
        box_count = 0
        class_name = "empty_negative"
        label_relative = ""

    image_rows.append({
        "image_path": str(image_path.relative_to(ROOT)),
        "label_path": label_relative,
        "video_group": group,
        "split": group_to_split[group],
        "image_type": image_type,
        "class": class_name,
        "bounding_boxes": box_count,
    })

# Smoke-positive images.
for location in ["Evo", "Heinola", "Karkkila", "Ruokolahti"]:
    image_dir = DATA / f"{location}-Images"
    label_dir = DATA / f"{location}-Labels"

    for image_path in sorted(image_dir.glob("*.jpg")):
        stem = image_path.stem

        if stem in BAD_EMPTY_LABELS:
            continue

        group = stem.rsplit("_frame", 1)[0]
        label_path = label_dir / f"{stem}.txt"

        add_image(
            image_path,
            group,
            label_path,
            "smoke_positive",
        )

# Verified empty-negative images.
for image_path in sorted((DATA / "Empty-Images").glob("*.jpg")):
    group = image_path.stem.rsplit("_frame", 1)[0]

    add_image(
        image_path,
        group,
        None,
        "empty_negative",
    )

# ---------------------------------------------------------
# Validate the manifest before saving.
# ---------------------------------------------------------

split_stats = defaultdict(
    lambda: {
        "images": 0,
        "positive": 0,
        "negative": 0,
        "boxes": 0,
        "groups": set(),
    }
)

for row in image_rows:
    s = split_stats[row["split"]]
    s["images"] += 1
    s["boxes"] += row["bounding_boxes"]
    s["groups"].add(row["video_group"])

    if row["image_type"] == "smoke_positive":
        s["positive"] += 1
    else:
        s["negative"] += 1

checks = {
    "total_images": len(image_rows) == 4949,
    "positive_images": sum(
        r["image_type"] == "smoke_positive" for r in image_rows
    ) == 4693,
    "negative_images": sum(
        r["image_type"] == "empty_negative" for r in image_rows
    ) == 256,
    "bounding_boxes": sum(
        r["bounding_boxes"] for r in image_rows
    ) == 4862,
    "all_31_groups_assigned": len(group_to_split) == 31,
    "all_splits_have_positive_and_negative": all(
        split_stats[s]["positive"] > 0
        and split_stats[s]["negative"] > 0
        for s in targets
    ),
    "all_images_exist": all(
        (ROOT / r["image_path"]).is_file() for r in image_rows
    ),
}

for split in targets:
    assigned = set(best_assignment[split])
    other = set().union(
        *(set(best_assignment[s]) for s in targets if s != split)
    )
    checks[f"{split}_group_isolation"] = not bool(assigned & other)

if not all(checks.values()):
    raise RuntimeError(
        "Split validation failed: "
        + json.dumps(checks, indent=2)
    )

# ---------------------------------------------------------
# Save manifest and validation report.
# ---------------------------------------------------------

manifest_path = OUTPUT / "boreal_group_split_manifest.csv"

with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(image_rows[0].keys()),
    )
    writer.writeheader()
    writer.writerows(image_rows)

report = {
    "dataset": "Boreal Forest Fire Subset A",
    "split_method": "Source-video-group isolation",
    "random_seed": SEED,
    "candidate_splits_evaluated": CANDIDATES,
    "selected_split_score": best_score,
    "total_images": len(image_rows),
    "total_groups": len(group_to_split),
    "total_positive_images": 4693,
    "total_verified_negative_images": 256,
    "total_boxes": 4862,
    "excluded_unannotated_smoke_images": 5,
    "splits": {},
    "checks": checks,
}

for split in targets:
    s = split_stats[split]
    report["splits"][split] = {
        "groups": len(s["groups"]),
        "images": s["images"],
        "positive_images": s["positive"],
        "negative_images": s["negative"],
        "bounding_boxes": s["boxes"],
        "image_percentage": round(
            100 * s["images"] / len(image_rows), 2
        ),
    }

report_path = OUTPUT / "boreal_group_split_validation.json"
report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("BOREAL VIDEO-INDEPENDENT SPLIT")
print("------------------------------")
print(f"Images: {len(image_rows)}")
print(f"Video groups: {len(group_to_split)}")
print(f"Excluded smoke images: 5")
print(f"Split candidates evaluated: {CANDIDATES}")

for split, s in report["splits"].items():
    print(f"\n{split.upper()}")
    for key, value in s.items():
        print(f"{key}: {value}")

print("\nVALIDATION")
for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

print(f"\nManifest: {manifest_path}")
print(f"Validation: {report_path}")
print("\nSPLIT: PASS")