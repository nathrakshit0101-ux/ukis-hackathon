
from pathlib import Path
import csv
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment


BASE = Path(__file__).resolve().parents[1]

IMAGE_DIR = (
    BASE / "data/processed/drone_datasets/"
    "boreal_subset_a/yolo_dataset/images/validation"
)

LABEL_DIR = (
    BASE / "data/processed/drone_datasets/"
    "boreal_subset_a/yolo_dataset/labels/validation"
)

CHECKPOINT = (
    BASE / "artifacts/boreal_smoke_yolo/"
    "boreal_smoke_yolo11n/weights/best.pt"
)

AUDIT_CSV = (
    BASE / "reports/"
    "boreal_smoke_validation_box_geometry.csv"
)

OUTPUT_DIR = (
    BASE / "reports/"
    "boreal_smoke_validation_outlier_visuals"
)

OUTPUT_IMAGE = OUTPUT_DIR / "validation_outlier_contact_sheet.jpg"
OUTPUT_CSV = OUTPUT_DIR / "validation_outlier_visual_comparison.csv"

IMGSZ = 320
CONF = 0.25
NMS_IOU = 0.70

CELL_W = 420
CELL_H = 310
COLUMNS = 5


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def load_ground_truth(label_path, width, height):
    boxes = []

    if not label_path.exists():
        return boxes

    with open(label_path, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split()

            if len(parts) != 5:
                continue

            _, cx, cy, bw, bh = map(float, parts)

            x1 = (cx - bw / 2) * width
            y1 = (cy - bh / 2) * height
            x2 = (cx + bw / 2) * width
            y2 = (cy + bh / 2) * height

            boxes.append([
                max(0, x1),
                max(0, y1),
                min(width, x2),
                min(height, y2)
            ])

    return boxes


def draw_box(draw, box, color, label, scale_x, scale_y):
    x1, y1, x2, y2 = box

    coords = [
        round(x1 * scale_x),
        round(y1 * scale_y),
        round(x2 * scale_x),
        round(y2 * scale_y)
    ]

    draw.rectangle(coords, outline=color, width=3)

    draw.text(
        (coords[0] + 3, max(0, coords[1] - 16)),
        label,
        fill=color
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    if not LABEL_DIR.exists():
        raise FileNotFoundError(LABEL_DIR)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    if not AUDIT_CSV.exists():
        raise FileNotFoundError(AUDIT_CSV)

    # Select the existing validation outliers.
    with open(AUDIT_CSV, "r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    outliers = [
        row for row in rows
        if float(row["area_ratio"]) > 1.5
    ]

    if len(outliers) != 25:
        raise RuntimeError(
            f"Expected 25 outliers, found {len(outliers)}."
        )

    print("Loading smoke detector...", flush=True)
    model = YOLO(str(CHECKPOINT))

    image_paths = []

    for row in outliers:
        path = IMAGE_DIR / row["image"]

        if not path.exists():
            raise FileNotFoundError(path)

        image_paths.append(path)

    print(
        f"Running validation-only inference on {len(image_paths)} images...",
        flush=True
    )

    results = model.predict(
        source=[str(p) for p in image_paths],
        imgsz=IMGSZ,
        conf=CONF,
        iou=NMS_IOU,
        device="cpu",
        verbose=False
    )

    if len(results) != len(outliers):
        raise RuntimeError(
            "Prediction count does not match image count."
        )

    sheet = Image.new(
        "RGB",
        (
            COLUMNS * CELL_W,
            math.ceil(len(outliers) / COLUMNS) * CELL_H
        ),
        "white"
    )

    sheet_draw = ImageDraw.Draw(sheet)
    comparison_rows = []

    for index, (row, result, image_path) in enumerate(
        zip(outliers, results, image_paths)
    ):

        original = cv2.imread(str(image_path))

        if original is None:
            raise RuntimeError(
                f"Could not read image: {image_path}"
            )

        height, width = original.shape[:2]

        gt_boxes = load_ground_truth(
            LABEL_DIR / f"{image_path.stem}.txt",
            width,
            height
        )

        pred_boxes = []

        if result.boxes is not None and len(result.boxes) > 0:
            pred_boxes = (
                result.boxes.xyxy.cpu().numpy().tolist()
            )

        # Match predictions to ground truth using maximum IoU.
        if gt_boxes and pred_boxes:
            matrix = np.zeros(
                (len(gt_boxes), len(pred_boxes)),
                dtype=float
            )

            for gi, gt in enumerate(gt_boxes):
                for pi, pred in enumerate(pred_boxes):
                    matrix[gi, pi] = box_iou(gt, pred)

            gt_indices, pred_indices = linear_sum_assignment(
                -matrix
            )

            matches = [
                (int(g), int(p), float(matrix[g, p]))
                for g, p in zip(gt_indices, pred_indices)
            ]

            best_match = max(
                matches,
                key=lambda item: item[2]
            )

            gt_index, pred_index, matched_iou = best_match

            gt_box = gt_boxes[gt_index]
            pred_box = pred_boxes[pred_index]

        else:
            gt_box = None
            pred_box = None
            matched_iou = 0.0

        # Resize while preserving aspect ratio.
        rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

        scale = min(
            (CELL_W - 20) / width,
            (CELL_H - 65) / height
        )

        display_w = round(width * scale)
        display_h = round(height * scale)

        resized = cv2.resize(
            rgb,
            (display_w, display_h),
            interpolation=cv2.INTER_AREA
        )

        panel = Image.new(
            "RGB",
            (CELL_W, CELL_H),
            "white"
        )

        panel.paste(
            Image.fromarray(resized),
            (
                (CELL_W - display_w) // 2,
                45
            )
        )

        panel_draw = ImageDraw.Draw(panel)

        offset_x = (CELL_W - display_w) // 2
        offset_y = 45

        def draw_scaled(box, color, label):
            x1, y1, x2, y2 = box

            coords = [
                offset_x + round(x1 * scale),
                offset_y + round(y1 * scale),
                offset_x + round(x2 * scale),
                offset_y + round(y2 * scale)
            ]

            panel_draw.rectangle(
                coords,
                outline=color,
                width=3
            )

            panel_draw.text(
                (coords[0] + 2, max(offset_y, coords[1] - 15)),
                label,
                fill=color
            )

        if gt_box is not None:
            draw_scaled(gt_box, "lime", "GT")

        if pred_box is not None:
            draw_scaled(pred_box, "red", "PRED")

        panel_draw.text(
            (6, 5),
            image_path.name,
            fill="black"
        )

        panel_draw.text(
            (6, CELL_H - 17),
            (
                f"Audit IoU={float(row['iou']):.3f} "
                f"Area={float(row['area_ratio']):.3f} "
                f"New IoU={matched_iou:.3f}"
            ),
            fill="black"
        )

        col = index % COLUMNS
        row_index = index // COLUMNS

        sheet.paste(
            panel,
            (col * CELL_W, row_index * CELL_H)
        )

        comparison_rows.append({
            "image": image_path.name,
            "audit_iou": row["iou"],
            "audit_area_ratio": row["area_ratio"],
            "new_best_iou": matched_iou,
            "ground_truth_boxes": len(gt_boxes),
            "predicted_boxes": len(pred_boxes),
            "matched_ground_truth": gt_index if gt_box is not None else "",
            "matched_prediction": pred_index if pred_box is not None else "",
        })

        print(
            f"[{index + 1:02d}/25] {image_path.name} "
            f"| audit IoU={float(row['iou']):.3f} "
            f"| new IoU={matched_iou:.3f}",
            flush=True
        )

    sheet.save(
        OUTPUT_IMAGE,
        quality=92
    )

    with open(
        OUTPUT_CSV,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(comparison_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(comparison_rows)

    print("\n" + "=" * 65)
    print("VALIDATION OUTLIER COMPARISON COMPLETE")
    print("=" * 65)

    print("Images compared:", len(comparison_rows))
    print("Green rectangles: Ground truth")
    print("Red rectangles: Model predictions")
    print("Contact sheet:", OUTPUT_IMAGE)
    print("Comparison CSV:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
