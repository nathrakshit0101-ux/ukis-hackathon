
from pathlib import Path
import csv
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    PROJECT_ROOT
    / "intelligence/data/raw/drone_datasets/uavs_ffdb"
)
EXTRACTED_ROOT = DATA_ROOT / "extracted"

PROCESSED_ROOT = (
    PROJECT_ROOT
    / "intelligence/data/processed/drone_datasets/uavs_ffdb"
)
SPLIT_MANIFEST = PROCESSED_ROOT / "uavs_ffdb_split_manifest.csv"

OUTPUT_ROOT = PROCESSED_ROOT / "detection"
IMAGE_OUTPUT_ROOT = OUTPUT_ROOT / "images"

TARGET_SIZE = 224
PADDING_COLOR = (114, 114, 114)

# Source XML coordinates are retained as stored.
# They are interpreted as continuous image-edge XYXY coordinates.
COORDINATE_CONVENTION = (
    "Source XML XYXY coordinates interpreted as continuous "
    "image-edge bounds; no one-based coordinate subtraction"
)


def find_column(fieldnames, candidates, description):
    lookup = {name.lower().strip(): name for name in fieldnames}

    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]

    raise ValueError(
        f"Could not identify {description} column. "
        f"Available columns: {fieldnames}"
    )


def resolve_source_path(value, description):
    if not value:
        raise ValueError(f"Missing {description} path in split manifest.")

    path = Path(value)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if path.is_file():
        return path.resolve()

    # Fallback: locate by filename inside the extracted dataset.
    matches = list(EXTRACTED_ROOT.rglob(Path(value).name))

    if len(matches) == 1:
        return matches[0].resolve()

    raise FileNotFoundError(
        f"Could not uniquely resolve {description}: {value}. "
        f"Matches found: {len(matches)}"
    )


def parse_bool(value):
    return str(value).strip().lower() in {
        "true", "1", "yes", "y"
    }


def prepare_image(source_path, destination_path):
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(source_path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        source_width, source_height = image.size

        if source_width <= 0 or source_height <= 0:
            raise ValueError(f"Invalid image dimensions: {source_path}")

        scale = min(
            TARGET_SIZE / source_width,
            TARGET_SIZE / source_height
        )

        resized_width = max(
            1, min(TARGET_SIZE, round(source_width * scale))
        )
        resized_height = max(
            1, min(TARGET_SIZE, round(source_height * scale))
        )

        resized = image.resize(
            (resized_width, resized_height),
            Image.Resampling.LANCZOS
        )

        canvas = Image.new(
            "RGB",
            (TARGET_SIZE, TARGET_SIZE),
            PADDING_COLOR
        )

        pad_left = (TARGET_SIZE - resized_width) // 2
        pad_top = (TARGET_SIZE - resized_height) // 2

        canvas.paste(resized, (pad_left, pad_top))
        canvas.save(destination_path, format="PNG")

    return {
        "source_width": source_width,
        "source_height": source_height,
        "resized_width": resized_width,
        "resized_height": resized_height,
        "scale_x": resized_width / source_width,
        "scale_y": resized_height / source_height,
        "pad_left": pad_left,
        "pad_top": pad_top,
    }


def read_annotations(xml_path, expected_width, expected_height):
    root = ET.parse(xml_path).getroot()

    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing image size in {xml_path}")

    xml_width = int(size.findtext("width"))
    xml_height = int(size.findtext("height"))

    if (xml_width, xml_height) != (
        expected_width, expected_height
    ):
        raise ValueError(
            f"XML/image dimensions mismatch in {xml_path}: "
            f"XML={xml_width}x{xml_height}, "
            f"image={expected_width}x{expected_height}"
        )

    boxes = []

    for obj in root.findall("object"):
        label = (obj.findtext("name") or "").strip().lower()

        if label != "fire":
            continue

        box = obj.find("bndbox")
        if box is None:
            raise ValueError(f"Missing bndbox in {xml_path}")

        x1, y1, x2, y2 = [
            float(box.findtext(key))
            for key in ("xmin", "ymin", "xmax", "ymax")
        ]

        values = (x1, y1, x2, y2)

        if not all(math.isfinite(v) for v in values):
            raise ValueError(
                f"Non-finite annotation coordinates in {xml_path}"
            )

        # The source audit confirmed every box is within image bounds
        # and has positive area. Keep a defensive validation here.
        if (
            x1 < 0 or y1 < 0
            or x2 > expected_width
            or y2 > expected_height
            or x2 <= x1
            or y2 <= y1
        ):
            raise ValueError(
                f"Invalid source box {values} in {xml_path}"
            )

        boxes.append((x1, y1, x2, y2))

    return boxes


def transform_box(box, transform):
    x1, y1, x2, y2 = box

    sx = transform["scale_x"]
    sy = transform["scale_y"]
    px = transform["pad_left"]
    py = transform["pad_top"]

    # Coordinates are interpreted as continuous image-edge bounds.
    tx1 = x1 * sx + px
    ty1 = y1 * sy + py
    tx2 = x2 * sx + px
    ty2 = y2 * sy + py

    # Clip only to the final image canvas.
    tx1 = max(0.0, min(float(TARGET_SIZE), tx1))
    ty1 = max(0.0, min(float(TARGET_SIZE), ty1))
    tx2 = max(0.0, min(float(TARGET_SIZE), tx2))
    ty2 = max(0.0, min(float(TARGET_SIZE), ty2))

    if tx2 <= tx1 or ty2 <= ty1:
        raise ValueError(
            f"Transformed box has no area: {box} -> "
            f"{(tx1, ty1, tx2, ty2)}"
        )

    return [tx1, ty1, tx2, ty2]


def main():
    if not SPLIT_MANIFEST.is_file():
        raise FileNotFoundError(
            f"Split manifest not found: {SPLIT_MANIFEST}"
        )

    with SPLIT_MANIFEST.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []

        image_column = find_column(
            fieldnames,
            ["image_path", "source_image_path", "source_path"],
            "image path"
        )

        split_column = find_column(
            fieldnames,
            ["split", "dataset_split"],
            "split"
        )

        class_column = find_column(
            fieldnames,
            ["class_label", "class", "label"],
            "class label"
        )

        detection_column = find_column(
            fieldnames,
            ["include_in_detection", "detection_include"],
            "detection inclusion"
        )

        rows = list(reader)

    selected = [
        row for row in rows
        if parse_bool(row[detection_column])
    ]

    if len(selected) != 1145:
        raise ValueError(
            f"Expected 1145 fire images in detection split; "
            f"found {len(selected)}"
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    coco_images = []
    coco_annotations = []
    detection_rows = []

    stats = Counter()
    annotation_id = 1

    for image_id, row in enumerate(selected, start=1):
        source_image = resolve_source_path(
            row[image_column], "image"
        )

        split = row[split_column].strip().lower()
        class_label = row[class_column].strip().lower()

        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unexpected split: {split}")

        if class_label not in {
            "evening_fire", "pre_evening_fire"
        }:
            raise ValueError(
                f"Unexpected detection class: {class_label}"
            )

        # XML files share the image filename stem.
        xml_matches = list(
            EXTRACTED_ROOT.rglob(source_image.stem + ".xml")
        )

        if len(xml_matches) != 1:
            raise FileNotFoundError(
                f"Expected one XML for {source_image.name}; "
                f"found {len(xml_matches)}"
            )

        xml_path = xml_matches[0]

        relative_output = (
            Path("images") / split / class_label
            / f"{source_image.stem}.png"
        )
        destination = OUTPUT_ROOT / relative_output

        transform = prepare_image(
            source_image, destination
        )

        source_boxes = read_annotations(
            xml_path,
            transform["source_width"],
            transform["source_height"]
        )

        if not source_boxes:
            raise ValueError(
                f"No fire boxes found for {source_image.name}"
            )

        image_record = {
            "id": image_id,
            "file_name": relative_output.as_posix(),
            "width": TARGET_SIZE,
            "height": TARGET_SIZE,
            "split": split,
            "class_label": class_label,
            "source_filename": source_image.name,
            "source_xml": str(
                xml_path.relative_to(PROJECT_ROOT)
            ),
            "source_width": transform["source_width"],
            "source_height": transform["source_height"],
            "resize_transform": transform,
        }
        coco_images.append(image_record)

        for source_box in source_boxes:
            transformed = transform_box(
                source_box, transform
            )

            x1, y1, x2, y2 = transformed
            width = x2 - x1
            height = y2 - y1

            coco_annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [x1, y1, width, height],
                "bbox_xyxy_pixels": transformed,
                "source_voc_xyxy": list(source_box),
                "bbox_yolo_normalized": [
                    ((x1 + x2) / 2) / TARGET_SIZE,
                    ((y1 + y2) / 2) / TARGET_SIZE,
                    width / TARGET_SIZE,
                    height / TARGET_SIZE,
                ],
                "area": width * height,
                "iscrowd": 0,
            })

            annotation_id += 1
            stats["boxes"] += 1

        stats[f"{split}_images"] += 1
        stats[f"{class_label}_images"] += 1
        stats["images"] += 1

        detection_rows.append({
            "image_id": image_id,
            "source_image": str(
                source_image.relative_to(PROJECT_ROOT)
            ),
            "source_xml": str(
                xml_path.relative_to(PROJECT_ROOT)
            ),
            "output_image": relative_output.as_posix(),
            "split": split,
            "class_label": class_label,
            "source_width": transform["source_width"],
            "source_height": transform["source_height"],
            "prepared_width": TARGET_SIZE,
            "prepared_height": TARGET_SIZE,
            "fire_box_count": len(source_boxes),
            "coordinate_convention": COORDINATE_CONVENTION,
        })

        if image_id % 100 == 0:
            print(
                f"Processed {image_id}/{len(selected)} images..."
            )

    # Verify every prepared image and annotation before writing reports.
    for record in coco_images:
        image_path = OUTPUT_ROOT / record["file_name"]

        with Image.open(image_path) as image:
            if image.size != (TARGET_SIZE, TARGET_SIZE):
                raise ValueError(
                    f"Incorrect prepared image size: {image_path}"
                )
            if image.mode != "RGB":
                raise ValueError(
                    f"Prepared image is not RGB: {image_path}"
                )
            image.verify()

    image_ids = {item["id"] for item in coco_images}

    if len(image_ids) != 1145:
        raise ValueError("Image ID uniqueness check failed.")

    if len(coco_annotations) != 1418:
        raise ValueError(
            f"Expected 1418 boxes, got {len(coco_annotations)}"
        )

    if any(
        item["image_id"] not in image_ids
        for item in coco_annotations
    ):
        raise ValueError("Orphan annotation found.")

    annotation_json = {
        "info": {
            "dataset": "UAVs-FFDB",
            "task": "fire_object_detection",
            "coordinate_convention": COORDINATE_CONVENTION,
            "source_annotation_format": "Pascal VOC XML",
            "prepared_image_size": TARGET_SIZE,
            "resize_method": "Lanczos with aspect-preserving letterbox",
            "padding_rgb": list(PADDING_COLOR),
            "source_box_count": 1418,
            "source_image_count": 1145,
            "local_uttarakhand_validation": False,
        },
        "licenses": [],
        "categories": [
            {"id": 1, "name": "fire", "supercategory": "fire"}
        ],
        "images": coco_images,
        "annotations": coco_annotations,
    }

    with (
        OUTPUT_ROOT / "detection_annotations.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(annotation_json, file, indent=2)

    manifest_path = OUTPUT_ROOT / "detection_manifest.csv"
    with manifest_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(detection_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(detection_rows)

    validation = {
        "dataset": "UAVs-FFDB",
        "task": "fire_object_detection",
        "status": "PASS",
        "source_images_expected": 1145,
        "source_images_processed": stats["images"],
        "source_boxes_expected": 1418,
        "source_boxes_processed": stats["boxes"],
        "prepared_image_size": [TARGET_SIZE, TARGET_SIZE],
        "prepared_image_mode": "RGB",
        "coordinate_convention": COORDINATE_CONVENTION,
        "source_box_audit": {
            "boxes_within_image_bounds": 1418,
            "zero_or_negative_area": 0,
            "outside_image_bounds": 0,
        },
        "split_image_counts": {
            "train": stats["train_images"],
            "validation": stats["validation_images"],
            "test": stats["test_images"],
        },
        "class_image_counts": {
            "evening_fire": stats["evening_fire_images"],
            "pre_evening_fire": stats["pre_evening_fire_images"],
        },
        "checks": {
            "expected_image_count": stats["images"] == 1145,
            "expected_box_count": stats["boxes"] == 1418,
            "all_images_readable": True,
            "all_images_224_rgb": True,
            "all_annotations_reference_valid_images": True,
            "all_transformed_boxes_have_positive_area": True,
            "source_coordinates_preserved_without_minus_one": True,
            "split_manifest_used": True,
        },
        "limitations": [
            "UAVs-FFDB imagery was collected in Adana, Turkey.",
            "This dataset is not locally validated for Uttarakhand.",
            "Flight/session independence of sequence-based splits "
            "has not been established.",
            "Fire bounding boxes are source annotations, not "
            "independent ground-truth verification.",
        ],
    }

    validation_path = (
        OUTPUT_ROOT / "detection_validation.json"
    )
    with validation_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(validation, file, indent=2)

    if not all(validation["checks"].values()):
        raise RuntimeError("One or more detection checks failed.")

    print("\nUAVs-FFDB DETECTION PREPARATION")
    print("--------------------------------")
    print(f"Images processed: {stats['images']}")
    print(f"Fire bounding boxes: {stats['boxes']}")
    print(f"Train images: {stats['train_images']}")
    print(f"Validation images: {stats['validation_images']}")
    print(f"Test images: {stats['test_images']}")
    print(f"Output: {OUTPUT_ROOT}")
    print("Validation: PASS")


if __name__ == "__main__":
    main()
