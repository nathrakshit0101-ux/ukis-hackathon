
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import json
import uuid

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]

FIRE_MODEL = (
    ROOT / "intelligence" / "artifacts"
    / "uavs_ffdb_yolo" / "uavs_ffdb_fire_yolo11n"
    / "weights" / "best.pt"
)

SMOKE_MODEL = (
    ROOT / "intelligence" / "artifacts"
    / "boreal_smoke_yolo" / "boreal_smoke_yolo11n"
    / "weights" / "best.pt"
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

FIRE_MODEL_ID = "uavs_ffdb_fire_yolo11n"
SMOKE_MODEL_ID = "boreal_smoke_yolo11n"

DISCLAIMER = (
    "Candidate visual detection only. Not a verified fire incident. "
    "Models were trained on international datasets and require "
    "Uttarakhand field validation."
)


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat()


def get_images(input_path):
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image: {input_path}")
        return [input_path]

    if input_path.is_dir():
        return sorted(
            p for p in input_path.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    raise FileNotFoundError(input_path)


def load_model(model_path, name):
    if not model_path.is_file():
        raise FileNotFoundError(
            f"{name} checkpoint not found: {model_path}"
        )

    print(f"Loading {name}: {model_path}")
    return YOLO(str(model_path))


def run_detector(
    model,
    image_path,
    model_id,
    image_size,
    threshold,
    inference_timestamp,
):
    results = model.predict(
        source=str(image_path),
        imgsz=image_size,
        conf=threshold,
        device="cpu",
        verbose=False,
        save=False,
    )

    result = results[0]

    # Original image dimensions: (height, width).
    image_height, image_width = result.orig_shape

    detections = []

    if result.boxes is None:
        return detections, image_width, image_height

    boxes = result.boxes.xyxy.cpu().tolist()
    confidences = result.boxes.conf.cpu().tolist()
    class_ids = result.boxes.cls.cpu().tolist()

    for box, confidence, class_id in zip(
        boxes, confidences, class_ids
    ):
        class_id = int(class_id)

        if isinstance(model.names, dict):
            class_name = model.names.get(
                class_id, str(class_id)
            )
        else:
            class_name = model.names[class_id]

        coordinates = [
            round(float(value), 2) for value in box
        ]

        detection = {
            # Required schema fields.
            "detection_id": str(uuid.uuid4()),
            "image_name": image_path.name,
            "model_id": model_id,
            "detected_class": class_name,
            "confidence": round(float(confidence), 6),
            "bounding_box": {
                "format": "xyxy",
                "coordinate_space": "original_image_pixels",
                "values": coordinates,
            },
            "image_width": int(image_width),
            "image_height": int(image_height),
            "inference_timestamp": inference_timestamp,
            "verification_status": "UNVERIFIED_CANDIDATE",

            # Existing integration contract compatibility.
            "detector": model_id,
            "class": class_name,
            "class_id": class_id,
            "bbox_xyxy_pixels": coordinates,
            "coordinate_format": (
                "x_min,y_min,x_max,y_max"
            ),
        }

        detections.append(detection)

    return detections, image_width, image_height


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Unified UAV fire and smoke candidate detection"
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to one image or a folder of images",
    )

    parser.add_argument(
        "--output",
        default="intelligence/outputs/unified_drone_detection",
        help="Output directory",
    )

    parser.add_argument(
        "--fire-conf", type=float, default=0.25
    )

    parser.add_argument(
        "--smoke-conf", type=float, default=0.25
    )

    args = parser.parse_args()

    if not 0 < args.fire_conf < 1:
        raise ValueError(
            "Fire confidence must be between 0 and 1."
        )

    if not 0 < args.smoke_conf < 1:
        raise ValueError(
            "Smoke confidence must be between 0 and 1."
        )

    input_path = Path(args.input).resolve()
    output_dir = (ROOT / args.output).resolve()

    images = get_images(input_path)

    if not images:
        raise RuntimeError("No supported images found.")

    print(f"Images to process: {len(images)}")

    fire_model = load_model(FIRE_MODEL, "Fire detector")
    smoke_model = load_model(SMOKE_MODEL, "Smoke detector")

    output_dir.mkdir(parents=True, exist_ok=True)

    image_records = []
    csv_rows = []

    fire_count = 0
    smoke_count = 0
    failed_images = []

    for index, image_path in enumerate(images, start=1):
        print(
            f"\nProcessing {index}/{len(images)}: "
            f"{image_path.name}"
        )

        timestamp = utc_timestamp()

        try:
            fire_detections, image_width, image_height = (
                run_detector(
                    fire_model,
                    image_path,
                    FIRE_MODEL_ID,
                    image_size=224,
                    threshold=args.fire_conf,
                    inference_timestamp=timestamp,
                )
            )

            smoke_detections, smoke_width, smoke_height = (
                run_detector(
                    smoke_model,
                    image_path,
                    SMOKE_MODEL_ID,
                    image_size=320,
                    threshold=args.smoke_conf,
                    inference_timestamp=timestamp,
                )
            )

            if (
                image_width != smoke_width
                or image_height != smoke_height
            ):
                raise RuntimeError(
                    "The two models returned inconsistent "
                    "original image dimensions."
                )

        except Exception as exc:
            print(f"IMAGE PROCESSING ERROR: {exc}")

            failed_images.append({
                "filename": image_path.name,
                "image": str(image_path),
                "error": str(exc),
            })

            image_records.append({
                "image": str(image_path),
                "filename": image_path.name,
                "inference_timestamp": timestamp,
                "status": "PROCESSING_ERROR",
                "error": str(exc),
                "interpretation": DISCLAIMER,
            })

            continue

        fire_count += len(fire_detections)
        smoke_count += len(smoke_detections)

        all_detections = (
            fire_detections + smoke_detections
        )

        image_records.append({
            "image": str(image_path),
            "filename": image_path.name,
            "image_width": image_width,
            "image_height": image_height,
            "inference_timestamp": timestamp,
            "fire_detection_count": len(fire_detections),
            "smoke_detection_count": len(smoke_detections),
            "candidate_detections": all_detections,
            "status": (
                "CANDIDATE_DETECTION"
                if all_detections
                else "NO_MODEL_DETECTION"
            ),
            "interpretation": DISCLAIMER,
        })

        for model_id, detections in [
            (FIRE_MODEL_ID, fire_detections),
            (SMOKE_MODEL_ID, smoke_detections),
        ]:
            if not detections:
                csv_rows.append({
                    "detection_id": "",
                    "image": str(image_path),
                    "image_name": image_path.name,
                    "model_id": model_id,
                    "detected_class": "",
                    "class_id": "",
                    "confidence": "",
                    "x_min": "",
                    "y_min": "",
                    "x_max": "",
                    "y_max": "",
                    "image_width": image_width,
                    "image_height": image_height,
                    "inference_timestamp": timestamp,
                    "verification_status": "",
                    "status": "NO_MODEL_DETECTION",
                })

                continue

            for detection in detections:
                x_min, y_min, x_max, y_max = (
                    detection["bbox_xyxy_pixels"]
                )

                csv_rows.append({
                    "detection_id": detection["detection_id"],
                    "image": str(image_path),
                    "image_name": image_path.name,
                    "model_id": model_id,
                    "detected_class": detection["detected_class"],
                    "class_id": detection["class_id"],
                    "confidence": detection["confidence"],
                    "x_min": x_min,
                    "y_min": y_min,
                    "x_max": x_max,
                    "y_max": y_max,
                    "image_width": image_width,
                    "image_height": image_height,
                    "inference_timestamp": timestamp,
                    "verification_status": (
                        detection["verification_status"]
                    ),
                    "status": "CANDIDATE_DETECTION",
                })

        print(
            f"Fire candidates: {len(fire_detections)} | "
            f"Smoke candidates: {len(smoke_detections)}"
        )

    summary = {
        "schema_version": "1.0",
        "project": "VanDrishti AI",
        "task": "uav_fire_smoke_candidate_detection",
        "record_type": "drone_visual_detection",
        "generated_utc": utc_timestamp(),
        "images_discovered": len(images),
        "images_processed": (
            len(images) - len(failed_images)
        ),
        "images_failed": len(failed_images),
        "fire_candidate_boxes": fire_count,
        "smoke_candidate_boxes": smoke_count,
        "confidence_thresholds": {
            "fire": args.fire_conf,
            "smoke": args.smoke_conf,
        },
        "models": {
            "fire": str(FIRE_MODEL),
            "smoke": str(SMOKE_MODEL),
        },
        "interpretation": DISCLAIMER,
        "important_note": (
            "Confidence scores from the two separately trained "
            "models are not directly comparable. "
            "Candidate detections are not confirmed incidents."
        ),
        "images": image_records,
        "failed_images": failed_images,
    }

    json_path = (
        output_dir / "unified_detection_results.json"
    )

    csv_path = (
        output_dir / "unified_detection_results.csv"
    )

    json_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    fieldnames = [
        "detection_id",
        "image",
        "image_name",
        "model_id",
        "detected_class",
        "class_id",
        "confidence",
        "x_min",
        "y_min",
        "x_max",
        "y_max",
        "image_width",
        "image_height",
        "inference_timestamp",
        "verification_status",
        "status",
    ]

    with csv_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\nUNIFIED DETECTION SUMMARY")
    print("-------------------------")
    print(f"Images discovered: {len(images)}")
    print(f"Images processed: {len(images) - len(failed_images)}")
    print(f"Images failed: {len(failed_images)}")
    print(f"Fire candidate boxes: {fire_count}")
    print(f"Smoke candidate boxes: {smoke_count}")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    print("\nINFERENCE COMPLETE")


if __name__ == "__main__":
    main()
