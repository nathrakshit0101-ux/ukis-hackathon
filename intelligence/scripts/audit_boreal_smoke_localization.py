
from pathlib import Path
import csv
import json
import statistics
from datetime import datetime, timezone

import numpy as np
from PIL import Image
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT / "intelligence/data/processed/drone_datasets/"
    "boreal_subset_a/yolo_dataset"
)

WEIGHTS = (
    ROOT / "intelligence/artifacts/boreal_smoke_yolo/"
    "boreal_smoke_yolo11n/weights/best.pt"
)

IMAGE_DIR = DATASET / "images/test"
LABEL_DIR = DATASET / "labels/test"

REPORT_DIR = ROOT / "intelligence/reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CSV_OUTPUT = REPORT_DIR / "boreal_smoke_localization_audit.csv"
JSON_OUTPUT = REPORT_DIR / "boreal_smoke_localization_audit.json"

IMAGE_SIZE = 320
CONFIDENCE = 0.25
NMS_IOU = 0.70
MATCH_IOU = 0.50

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)

    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def load_ground_truth(label_path, width, height):
    boxes = []

    if not label_path.exists():
        return boxes

    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        values = line.split()

        if not values:
            continue

        if len(values) != 5:
            raise ValueError(
                f"Invalid label format: {label_path}, line {line_number}"
            )

        class_id, xc, yc, bw, bh = map(float, values)

        if int(class_id) != 0:
            raise ValueError(
                f"Unexpected class ID in {label_path}: {class_id}"
            )

        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height

        boxes.append([
            max(0.0, min(width, x1)),
            max(0.0, min(height, y1)),
            max(0.0, min(width, x2)),
            max(0.0, min(height, y2)),
        ])

    return boxes


def greedy_match(predictions, ground_truth):
    candidates = []

    for pi, pred in enumerate(predictions):
        for gi, gt in enumerate(ground_truth):
            overlap = box_iou(pred["box"], gt)

            if overlap >= MATCH_IOU:
                candidates.append((overlap, pi, gi))

    candidates.sort(reverse=True)

    used_predictions = set()
    used_ground_truth = set()
    matches = []

    for overlap, pi, gi in candidates:
        if pi in used_predictions or gi in used_ground_truth:
            continue

        used_predictions.add(pi)
        used_ground_truth.add(gi)

        pred = predictions[pi]
        gt = ground_truth[gi]

        pred_area = (
            max(0.0, pred["box"][2] - pred["box"][0])
            * max(0.0, pred["box"][3] - pred["box"][1])
        )

        gt_area = (
            max(0.0, gt[2] - gt[0])
            * max(0.0, gt[3] - gt[1])
        )

        area_ratio = pred_area / gt_area if gt_area > 0 else None

        matches.append({
            "prediction_index": pi,
            "ground_truth_index": gi,
            "iou": overlap,
            "confidence": pred["confidence"],
            "predicted_area_pixels": pred_area,
            "ground_truth_area_pixels": gt_area,
            "predicted_to_ground_truth_area_ratio": area_ratio,
        })

    return matches, used_predictions, used_ground_truth


def main():
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"Checkpoint not found: {WEIGHTS}")

    if not IMAGE_DIR.exists() or not LABEL_DIR.exists():
        raise FileNotFoundError("Held-out test image or label directory missing.")

    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        raise RuntimeError("No held-out test images found.")

    print("=" * 65)
    print("BOREAL SMOKE - HELD-OUT LOCALIZATION AUDIT")
    print("=" * 65)
    print(f"Images: {len(images)}")
    print(f"Checkpoint: {WEIGHTS}")
    print(f"Confidence threshold: {CONFIDENCE}")
    print(f"Matching IoU threshold: {MATCH_IOU}")
    print()

    model = YOLO(str(WEIGHTS))

    rows = []
    total_gt = 0
    total_predictions = 0
    total_matched = 0
    missing_labels = 0
    iou_values = []
    area_ratios = []
    confidence_values = []

    for image_number, image_path in enumerate(images, start=1):
        with Image.open(image_path) as image:
            width, height = image.size

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            missing_labels += 1
            continue

        gt_boxes = load_ground_truth(label_path, width, height)
        total_gt += len(gt_boxes)

        result = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            iou=NMS_IOU,
            device="cpu",
            verbose=False,
        )[0]

        predictions = []

        if result.boxes is not None and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()

            for box, confidence, class_id in zip(
                xyxy, confidences, classes
            ):
                if int(class_id) != 0:
                    continue

                predictions.append({
                    "box": box.astype(float).tolist(),
                    "confidence": float(confidence),
                })

        total_predictions += len(predictions)

        matches, used_predictions, used_gt = greedy_match(
            predictions, gt_boxes
        )

        total_matched += len(matches)

        for match in matches:
            ratio = match["predicted_to_ground_truth_area_ratio"]

            iou_values.append(match["iou"])
            confidence_values.append(match["confidence"])

            if ratio is not None:
                area_ratios.append(ratio)

            rows.append({
                "image": image_path.name,
                "ground_truth_index": match["ground_truth_index"],
                "prediction_index": match["prediction_index"],
                "confidence": round(match["confidence"], 6),
                "iou": round(match["iou"], 6),
                "predicted_area_pixels": round(
                    match["predicted_area_pixels"], 2
                ),
                "ground_truth_area_pixels": round(
                    match["ground_truth_area_pixels"], 2
                ),
                "area_ratio": round(ratio, 6) if ratio is not None else "",
                "oversized_1_5x": ratio > 1.5 if ratio is not None else "",
                "oversized_2x": ratio > 2.0 if ratio is not None else "",
            })

        if image_number % 50 == 0 or image_number == len(images):
            print(
                f"Processed {image_number}/{len(images)} images | "
                f"predictions={total_predictions} | "
                f"matches={total_matched}"
            )

    if missing_labels:
        print(f"WARNING: Images without label files: {missing_labels}")

    with CSV_OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()) if rows else [
                "image", "ground_truth_index", "prediction_index",
                "confidence", "iou", "predicted_area_pixels",
                "ground_truth_area_pixels", "area_ratio",
                "oversized_1_5x", "oversized_2x"
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    precision = (
        total_matched / total_predictions
        if total_predictions else 0.0
    )

    recall = total_matched / total_gt if total_gt else 0.0

    summary = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "Boreal Forest Fire Subset A",
        "split": "held-out test",
        "checkpoint": str(WEIGHTS),
        "image_count": len(images),
        "images_without_labels": missing_labels,
        "ground_truth_boxes": total_gt,
        "predicted_boxes": total_predictions,
        "matched_boxes_at_iou_0_50": total_matched,
        "unmatched_predictions": total_predictions - total_matched,
        "unmatched_ground_truth": total_gt - total_matched,
        "precision_at_iou_0_50": precision,
        "recall_at_iou_0_50": recall,
        "mean_matched_iou": (
            statistics.mean(iou_values) if iou_values else None
        ),
        "median_matched_iou": (
            statistics.median(iou_values) if iou_values else None
        ),
        "mean_area_ratio": (
            statistics.mean(area_ratios) if area_ratios else None
        ),
        "median_area_ratio": (
            statistics.median(area_ratios) if area_ratios else None
        ),
        "area_ratio_over_1_5_count": sum(
            ratio > 1.5 for ratio in area_ratios
        ),
        "area_ratio_over_2_count": sum(
            ratio > 2.0 for ratio in area_ratios
        ),
        "area_ratio_over_1_5_fraction": (
            sum(ratio > 1.5 for ratio in area_ratios) / len(area_ratios)
            if area_ratios else None
        ),
        "mean_matched_confidence": (
            statistics.mean(confidence_values)
            if confidence_values else None
        ),
        "settings": {
            "imgsz": IMAGE_SIZE,
            "confidence": CONFIDENCE,
            "nms_iou": NMS_IOU,
            "matching_iou": MATCH_IOU,
            "device": "CPU",
        },
        "interpretation_warning": (
            "Area ratio above 1.5 is a screening flag, not proof of "
            "over-detection. Annotation boundaries and irregular smoke "
            "plumes affect box geometry. This is a diagnostic audit, "
            "not a replacement for the original held-out evaluation."
        ),
    }

    JSON_OUTPUT.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 65)
    print("AUDIT SUMMARY")
    print("=" * 65)
    print(json.dumps(summary, indent=2))
    print()
    print(f"CSV: {CSV_OUTPUT}")
    print(f"JSON: {JSON_OUTPUT}")


if __name__ == "__main__":
    main()
