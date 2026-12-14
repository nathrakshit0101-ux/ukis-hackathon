
from pathlib import Path
import csv
import json
from PIL import Image

INPUT_MANIFEST = Path(
    "intelligence/data/processed/drone_datasets/uavs_ffdb/"
    "uavs_ffdb_split_manifest.csv"
)
OUTPUT_ROOT = Path(
    "intelligence/data/processed/drone_datasets/uavs_ffdb/classification"
)

IMAGE_SIZE = 224
PADDING_RGB = (114, 114, 114)

CLASSES = [
    "evening_fire",
    "evening_forest",
    "pre_evening_fire",
    "pre_evening_forest",
]
SPLITS = ["train", "validation", "test"]


def letterbox(image):
    image = image.convert("RGB")
    width, height = image.size

    scale = min(IMAGE_SIZE / width, IMAGE_SIZE / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "RGB", (IMAGE_SIZE, IMAGE_SIZE), PADDING_RGB
    )

    left = (IMAGE_SIZE - new_width) // 2
    top = (IMAGE_SIZE - new_height) // 2
    canvas.paste(resized, (left, top))

    return canvas, {
        "original_width": width,
        "original_height": height,
        "resized_width": new_width,
        "resized_height": new_height,
        "padding_left": left,
        "padding_top": top,
        "padding_right": IMAGE_SIZE - new_width - left,
        "padding_bottom": IMAGE_SIZE - new_height - top,
    }


def is_valid_image(path):
    try:
        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:
            return (
                image.size == (IMAGE_SIZE, IMAGE_SIZE)
                and image.mode == "RGB"
            )
    except Exception:
        return False


def main():
    if not INPUT_MANIFEST.is_file():
        raise FileNotFoundError(INPUT_MANIFEST)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    with INPUT_MANIFEST.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        records = list(csv.DictReader(file))

    prepared = []
    counts = {
        split: {label: 0 for label in CLASSES}
        for split in SPLITS
    }

    created = 0
    reused = 0
    repaired = 0

    for record in records:
        if record["include_in_classification"].lower() != "true":
            continue

        split = record["split"]
        label = record["class_label"]

        if split not in SPLITS or label not in CLASSES:
            raise ValueError(f"Unexpected split/class: {split}/{label}")

        source = Path(record["image_path"])
        if not source.is_file():
            raise FileNotFoundError(source)

        destination = (
            OUTPUT_ROOT / "images" / split / label
            / f"{source.stem}.png"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)

        existed = destination.exists()
        valid = existed and is_valid_image(destination)

        if valid:
            reused += 1
            transform = {}
        else:
            with Image.open(source) as original:
                processed, transform = letterbox(original)

            # Save to a temporary file first, then replace the bad or
            # missing destination only after successful image creation.
            temporary = destination.with_name(
                destination.stem + ".tmp.png"
            )
            processed.save(
                temporary, format="PNG", optimize=True
            )

            if not is_valid_image(temporary):
                temporary.unlink(missing_ok=True)
                raise RuntimeError(
                    f"New image failed verification: {temporary}"
                )

            temporary.replace(destination)

            if existed:
                repaired += 1
            else:
                created += 1

        prepared.append({
            "source_image": str(source),
            "prepared_image": str(destination),
            "class_label": label,
            "split": split,
            "sequence_number": int(record["sequence_number"]),
            "source_sha256": record["sha256"],
            **transform,
        })

        counts[split][label] += 1

    checks = {
        "total_unique_images_1633": len(prepared) == 1633,
        "all_expected_split_counts": (
            counts["train"] == {
                "evening_fire": 247,
                "evening_forest": 200,
                "pre_evening_fire": 553,
                "pre_evening_forest": 138,
            }
            and counts["validation"] == {
                "evening_fire": 53,
                "evening_forest": 43,
                "pre_evening_fire": 119,
                "pre_evening_forest": 32,
            }
            and counts["test"] == {
                "evening_fire": 54,
                "evening_forest": 43,
                "pre_evening_fire": 119,
                "pre_evening_forest": 32,
            }
        ),
        "all_prepared_images_readable_and_correct":
            all(is_valid_image(Path(r["prepared_image"])) for r in prepared),
    }

    manifest_path = OUTPUT_ROOT / "classification_manifest.csv"
    with manifest_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(prepared[0].keys())
        )
        writer.writeheader()
        writer.writerows(prepared)

    report = {
        "dataset": "UAVs-FFDB four-class classification",
        "input_dimensions": [IMAGE_SIZE, IMAGE_SIZE],
        "colour_mode": "RGB",
        "resize": "Aspect-preserving Lanczos with centred padding",
        "padding_rgb": list(PADDING_RGB),
        "augmentation": "None",
        "original_images_modified": False,
        "prepared_images": len(prepared),
        "newly_created": created,
        "previously_existing_and_reused": reused,
        "corrupted_or_invalid_images_repaired": repaired,
        "split_class_counts": counts,
        "validation_checks": checks,
        "validation_status": "PASS" if all(checks.values()) else "FAIL",
        "limitations": [
            "Source dataset collected in Adana, Turkey, not Uttarakhand.",
            "Filename sequence is a split proxy, not verified flight independence.",
            "Folder labels are inherited from the source dataset.",
        ],
    }

    report_path = OUTPUT_ROOT / "classification_validation.json"
    report_path.write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("CLASSIFICATION PREPROCESSING")
    print("----------------------------")
    print("Total prepared:", len(prepared))
    print("New images created:", created)
    print("Valid images reused:", reused)
    print("Invalid images repaired:", repaired)

    for split in SPLITS:
        print(f"\n{split.upper()}")
        for label in CLASSES:
            print(f"  {label}: {counts[split][label]}")

    print("\nVALIDATION")
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")

    print("\nSTATUS:", report["validation_status"])
    print("Manifest:", manifest_path)
    print("Report:", report_path)

    if not all(checks.values()):
        raise SystemExit("Classification preprocessing validation failed.")


if __name__ == "__main__":
    main()
