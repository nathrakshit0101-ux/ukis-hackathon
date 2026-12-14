
from pathlib import Path
import csv
import json
import statistics
from datetime import datetime, timezone

from PIL import Image
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT / "intelligence/data/processed/drone_datasets/"
    "boreal_subset_a/yolo_dataset"
)

IMAGE_DIR = DATASET / "images/validation"
LABEL_DIR = DATASET / "labels/validation"

WEIGHTS = (
    ROOT / "intelligence/artifacts/boreal_smoke_yolo/"
    "boreal_smoke_yolo11n/weights/best.pt"
)

REPORT_DIR = ROOT / "intelligence/reports"
CSV_OUTPUT = REPORT_DIR / "boreal_smoke_validation_box_geometry.csv"
JSON_OUTPUT = REPORT_DIR / "boreal_smoke_validation_box_geometry.json"

IMAGE_SIZE = 320
CONFIDENCE = 0.25
NMS_IOU = 0.70
MATCH_IOU = 0.50

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def calculate_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)

    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def read_labels(path, width, height):
    boxes = []

    for line in path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if not values:
            continue

        class_id, xc, yc, bw, bh = map(float, values)

        if int(class_id) != 0:
            raise ValueError(f"Unexpected class ID in {path}")

        boxes.append([
            (xc - bw / 2) * width,
            (yc - bh / 2) * height,
            (xc + bw / 2) * width,
            (yc + bh / 2) * height,
        ])

    return boxes


def match_boxes(predictions, ground_truth):
    candidates = []

    for pi, pred in enumerate(predictions):
        for gi, gt in enumerate(ground_truth):
            iou = calculate_iou(pred["box"], gt)
            if iou >= MATCH_IOU:
                candidates.append((iou, pi, gi))

    candidates.sort(reverse=True)

    used_p = set()
    used_g = set()
    matches = []

    for iou, pi, gi in candidates:
        if pi in used_p or gi in used_g:
            continue

        used_p.add(pi)
        used_g.add(gi)
        matches.append((iou, pi, gi))

    return matches


def main():
    if not WEIGHTS.exists():
        raise FileNotFoundError(WEIGHTS)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in EXTENSIONS
    )

    model = YOLO(str(WEIGHTS))
    rows = []

    print("=" * 65)
    print("BOREAL SMOKE - VALIDATION BOX GEOMETRY AUDIT")
    print("=" * 65)
    print(f"Validation images: {len(images)}")
    print("Measuring width, height, aspect ratio and centre displacement.")
    print()

    for number, image_path in enumerate(images, start=1):
        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        with Image.open(image_path) as image:
            width, height = image.size

        gt_boxes = read_labels(label_path, width, height)

        result = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            iou=NMS_IOU,
            device="cpu",
            verbose=False,
        )[0]

        predictions = []

        if result.boxes is not None:
            for box, confidence, class_id in zip(
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                result.boxes.cls.cpu().numpy(),
            ):
                if int(class_id) == 0:
                    predictions.append({
                        "box": box.astype(float).tolist(),
                        "confidence": float(confidence),
                    })

        matches = match_boxes(predictions, gt_boxes)

        for iou, pi, gi in matches:
            pred = predictions[pi]
            p = pred["box"]
            g = gt_boxes[gi]

            pw = max(0.0, p[2] - p[0])
            ph = max(0.0, p[3] - p[1])
            gw = max(0.0, g[2] - g[0])
            gh = max(0.0, g[3] - g[1])

            if min(pw, ph, gw, gh) <= 0:
                continue

            pcx = (p[0] + p[2]) / 2
            pcy = (p[1] + p[3]) / 2
            gcx = (g[0] + g[2]) / 2
            gcy = (g[1] + g[3]) / 2

            width_ratio = pw / gw
            height_ratio = ph / gh

            center_dx = (pcx - gcx) / gw
            center_dy = (pcy - gcy) / gh

            rows.append({
                "image": image_path.name,
                "sequence": image_path.stem.rsplit("_frame", 1)[0],
                "frame": image_path.stem.rsplit("_frame", 1)[-1],
                "confidence": round(pred["confidence"], 6),
                "iou": round(iou, 6),
                "predicted_width": round(pw, 2),
                "ground_truth_width": round(gw, 2),
                "width_ratio": round(width_ratio, 6),
                "predicted_height": round(ph, 2),
                "ground_truth_height": round(gh, 2),
                "height_ratio": round(height_ratio, 6),
                "predicted_aspect_ratio": round(pw / ph, 6),
                "ground_truth_aspect_ratio": round(gw / gh, 6),
                "center_dx_gt_widths": round(center_dx, 6),
                "center_dy_gt_heights": round(center_dy, 6),
                "center_offset_normalized": round(
                    (center_dx ** 2 + center_dy ** 2) ** 0.5, 6
                ),
                "area_ratio": round(width_ratio * height_ratio, 6),
            })

        if number % 100 == 0 or number == len(images):
            print(f"Processed {number}/{len(images)} images")

    if not rows:
        raise RuntimeError("No matched boxes available for geometry analysis.")

    fields = list(rows[0].keys())

    with CSV_OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def mean(values):
        return statistics.mean(values) if values else None

    def median(values):
        return statistics.median(values) if values else None

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "Boreal Forest Fire Subset A",
        "split": "validation",
        "checkpoint": str(WEIGHTS),
        "matched_boxes": len(rows),
        "mean_iou": mean([r["iou"] for r in rows]),
        "median_iou": median([r["iou"] for r in rows]),
        "mean_width_ratio": mean([r["width_ratio"] for r in rows]),
        "median_width_ratio": median([r["width_ratio"] for r in rows]),
        "mean_height_ratio": mean([r["height_ratio"] for r in rows]),
        "median_height_ratio": median([r["height_ratio"] for r in rows]),
        "mean_area_ratio": mean([r["area_ratio"] for r in rows]),
        "median_area_ratio": median([r["area_ratio"] for r in rows]),
        "mean_normalized_center_offset": mean(
            [r["center_offset_normalized"] for r in rows]
        ),
        "width_ratio_over_1_5": sum(
            r["width_ratio"] > 1.5 for r in rows
        ),
        "height_ratio_over_1_5": sum(
            r["height_ratio"] > 1.5 for r in rows
        ),
        "area_ratio_over_1_5": sum(
            r["area_ratio"] > 1.5 for r in rows
        ),
        "settings": {
            "imgsz": IMAGE_SIZE,
            "confidence": CONFIDENCE,
            "nms_iou": NMS_IOU,
            "matching_iou": MATCH_IOU,
            "device": "CPU",
        },
    }

    JSON_OUTPUT.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 65)
    print("VALIDATION GEOMETRY SUMMARY")
    print("=" * 65)
    print(json.dumps(summary, indent=2))
    print()
    print(f"CSV: {CSV_OUTPUT}")
    print(f"JSON: {JSON_OUTPUT}")


if __name__ == "__main__":
    main()
