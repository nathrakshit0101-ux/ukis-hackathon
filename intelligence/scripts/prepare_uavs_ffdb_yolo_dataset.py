
from pathlib import Path
from collections import defaultdict, Counter
import json
import hashlib

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    ROOT / "data" / "processed" / "drone_datasets"
    / "uavs_ffdb" / "detection"
)

ANNOTATION_JSON = DATASET_DIR / "detection_annotations.json"
LABELS_DIR = DATASET_DIR / "labels"
YAML_PATH = DATASET_DIR / "uavs_ffdb_fire.yaml"

REPORT_PATH = DATASET_DIR / "yolo_conversion_validation.json"

EXPECTED_IMAGES = 1145
EXPECTED_BOXES = 1418
EXPECTED_SPLITS = {
    "train": 800,
    "validation": 172,
    "test": 173,
}

def fail(message):
    raise RuntimeError(message)

def main():
    if not ANNOTATION_JSON.exists():
        fail(f"Missing annotation JSON: {ANNOTATION_JSON}")

    data = json.loads(
        ANNOTATION_JSON.read_text(encoding="utf-8")
    )

    required_keys = {
        "info", "licenses", "categories", "images", "annotations"
    }

    if not required_keys.issubset(data):
        fail("Annotation JSON is missing required top-level keys.")

    categories = data["categories"]
    if len(categories) != 1:
        fail(f"Expected one detection class; found {len(categories)}.")

    category = categories[0]
    if category["name"] != "fire":
        fail(f"Unexpected detection category: {category['name']}")

    category_id = category["id"]

    images = data["images"]
    annotations = data["annotations"]

    if len(images) != EXPECTED_IMAGES:
        fail(f"Expected {EXPECTED_IMAGES} images; found {len(images)}.")

    if len(annotations) != EXPECTED_BOXES:
        fail(f"Expected {EXPECTED_BOXES} boxes; found {len(annotations)}.")

    image_by_id = {}
    split_counts = Counter()
    boxes_by_image = defaultdict(list)
    seen_annotation_ids = set()

    for image in images:
        image_id = image["id"]

        if image_id in image_by_id:
            fail(f"Duplicate image ID: {image_id}")

        image_by_id[image_id] = image

        split = image["split"]
        if split not in EXPECTED_SPLITS:
            fail(f"Unexpected split: {split}")

        split_counts[split] += 1

        image_path = DATASET_DIR / Path(image["file_name"])
        if not image_path.is_file():
            fail(f"Prepared image missing: {image_path}")

        if image["width"] != 224 or image["height"] != 224:
            fail(f"Unexpected image dimensions: {image_path}")

    if dict(split_counts) != EXPECTED_SPLITS:
        fail(f"Split counts mismatch: {dict(split_counts)}")

    for annotation in annotations:
        annotation_id = annotation["id"]

        if annotation_id in seen_annotation_ids:
            fail(f"Duplicate annotation ID: {annotation_id}")

        seen_annotation_ids.add(annotation_id)

        image_id = annotation["image_id"]
        if image_id not in image_by_id:
            fail(f"Annotation references unknown image ID: {image_id}")

        if annotation["category_id"] != category_id:
            fail(f"Unexpected category ID in annotation {annotation_id}")

        values = annotation.get("bbox_yolo_normalized")

        if not isinstance(values, list) or len(values) != 4:
            fail(f"Invalid normalized box in annotation {annotation_id}")

        cx, cy, width, height = map(float, values)

        if not all(0.0 <= value <= 1.0 for value in values):
            fail(f"Normalized coordinate outside [0,1]: {annotation_id}")

        if width <= 0 or height <= 0:
            fail(f"Non-positive box dimensions: {annotation_id}")

        if cx - width / 2 < -1e-6 or cx + width / 2 > 1.000001:
            fail(f"Box exceeds horizontal image bounds: {annotation_id}")

        if cy - height / 2 < -1e-6 or cy + height / 2 > 1.000001:
            fail(f"Box exceeds vertical image bounds: {annotation_id}")

        boxes_by_image[image_id].append(values)

    if len(boxes_by_image) != EXPECTED_IMAGES:
        fail(
            "Some detection images have no boxes: "
            f"{EXPECTED_IMAGES - len(boxes_by_image)}"
        )

    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    generated_label_paths = set()
    total_written_boxes = 0
    split_box_counts = Counter()

    for image in images:
        image_id = image["id"]

        relative_image_path = Path(image["file_name"])
        relative_image_path = relative_image_path.relative_to("images")

        label_path = (
            LABELS_DIR
            / relative_image_path.with_suffix(".txt")
        )

        label_path.parent.mkdir(parents=True, exist_ok=True)

        lines = []

        for box in boxes_by_image[image_id]:
            cx, cy, width, height = map(float, box)

            # One detection class: fire = class ID 0.
            lines.append(
                f"0 {cx:.10f} {cy:.10f} "
                f"{width:.10f} {height:.10f}"
            )

        label_path.write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8"
        )

        generated_label_paths.add(label_path.resolve())

        total_written_boxes += len(lines)
        split_box_counts[image["split"]] += len(lines)

    # Verify every generated label file and every label row.
    actual_label_files = list(LABELS_DIR.rglob("*.txt"))

    if len(actual_label_files) != EXPECTED_IMAGES:
        fail(
            f"Expected {EXPECTED_IMAGES} label files; "
            f"found {len(actual_label_files)}."
        )

    verified_boxes = 0

    for label_path in actual_label_files:
        if label_path.resolve() not in generated_label_paths:
            fail(f"Unexpected stale label file: {label_path}")

        for line_number, line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(), 1
        ):
            parts = line.split()

            if len(parts) != 5:
                fail(f"Malformed label: {label_path}, line {line_number}")

            class_id = int(parts[0])
            values = list(map(float, parts[1:]))

            if class_id != 0:
                fail(f"Unexpected class ID in {label_path}")

            if not all(0 <= value <= 1 for value in values):
                fail(f"Invalid normalized values in {label_path}")

            if values[2] <= 0 or values[3] <= 0:
                fail(f"Invalid box dimensions in {label_path}")

            verified_boxes += 1

    if total_written_boxes != EXPECTED_BOXES:
        fail(f"Written box count mismatch: {total_written_boxes}")

    if verified_boxes != EXPECTED_BOXES:
        fail(f"Verified box count mismatch: {verified_boxes}")

    yaml_content = """# UAVs-FFDB fire object-detection dataset
path: .
train: images/train
val: images/validation
test: images/test

nc: 1
names:
  0: fire
"""

    YAML_PATH.write_text(yaml_content, encoding="utf-8")

    # Verify the YAML file was written with all required paths.
    yaml_check = YAML_PATH.read_text(encoding="utf-8")

    for required in (
        "train: images/train",
        "val: images/validation",
        "test: images/test",
        "0: fire",
    ):
        if required not in yaml_check:
            fail(f"Dataset YAML missing required entry: {required}")

    report = {
        "dataset": "UAVs-FFDB",
        "task": "fire_object_detection",
        "status": "PASS",
        "source_annotation_json": str(ANNOTATION_JSON),
        "dataset_yaml": str(YAML_PATH),
        "images": EXPECTED_IMAGES,
        "label_files": len(actual_label_files),
        "source_boxes": EXPECTED_BOXES,
        "written_boxes": total_written_boxes,
        "verified_boxes": verified_boxes,
        "class_mapping": {
            "source_category_id": category_id,
            "yolo_class_id": 0,
            "name": "fire",
        },
        "split_image_counts": dict(split_counts),
        "split_box_counts": dict(split_box_counts),
        "checks": {
            "expected_images": True,
            "expected_boxes": True,
            "all_images_exist": True,
            "all_images_224": True,
            "all_images_have_boxes": True,
            "all_label_files_written": True,
            "all_boxes_normalized": True,
            "all_boxes_positive_area": True,
            "all_boxes_within_image": True,
            "train_validation_test_preserved": True,
            "dataset_yaml_written": True,
        },
        "limitations": [
            "UAVs-FFDB imagery was collected in Adana, Turkey.",
            "The dataset is not locally validated for Uttarakhand.",
            "Sequence-based splits do not establish flight/session independence.",
            "Source bounding boxes are not independent ground-truth verification.",
        ],
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nUAVs-FFDB YOLO CONVERSION")
    print("-------------------------")
    print(f"Images: {EXPECTED_IMAGES}")
    print(f"Label files: {len(actual_label_files)}")
    print(f"Bounding boxes: {verified_boxes}")
    print(f"Train images: {split_counts['train']}")
    print(f"Validation images: {split_counts['validation']}")
    print(f"Test images: {split_counts['test']}")
    print(f"Dataset YAML: {YAML_PATH}")
    print(f"Validation report: {REPORT_PATH}")
    print("Validation: PASS")

if __name__ == "__main__":
    main()
