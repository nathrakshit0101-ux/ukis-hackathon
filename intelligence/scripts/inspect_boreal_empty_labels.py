
from pathlib import Path
import csv
from PIL import Image, ImageOps, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    PROJECT_ROOT
    / "intelligence"
    / "data"
    / "raw"
    / "drone_datasets"
    / "boreal_subset_a"
    / "extracted"
    / "Boreal-Forest-Fire"
    / "Boreal-Forest-Fire-Subset-A"
)

REPORT_DIR = PROJECT_ROOT / "intelligence" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

EMPTY_LABELS = [
    ("Karkkila", "karkkila_DJI_0004_frame132.txt"),
    ("Evo", "evoDJI_0001_frame23.txt"),
    ("Ruokolahti", "ruokolahti_DJI_0087_frame46.txt"),
    ("Ruokolahti", "ruokolahti_DJI_0087_frame259.txt"),
    ("Ruokolahti", "ruokolahti_DJI_0087_frame249.txt"),
]

THUMBNAIL_SIZE = (640, 420)
HEADER_HEIGHT = 55
GAP = 18
COLUMNS = 2


def main():
    records = []
    panels = []

    for location, label_name in EMPTY_LABELS:
        label_path = DATA_ROOT / f"{location}-Labels" / label_name
        image_name = Path(label_name).with_suffix(".jpg").name
        image_path = DATA_ROOT / f"{location}-Images" / image_name

        if not label_path.exists():
            raise FileNotFoundError(f"Missing label: {label_path}")

        if label_path.read_text(encoding="utf-8").strip():
            raise ValueError(f"Label is no longer empty: {label_path}")

        if not image_path.exists():
            raise FileNotFoundError(f"Matching image not found: {image_path}")

        with Image.open(image_path) as source:
            source.load()
            width, height = source.size
            image = source.convert("RGB")

        thumbnail = ImageOps.contain(image, THUMBNAIL_SIZE)
        panel = Image.new("RGB", THUMBNAIL_SIZE, "white")
        x = (THUMBNAIL_SIZE[0] - thumbnail.width) // 2
        y = (THUMBNAIL_SIZE[1] - thumbnail.height) // 2
        panel.paste(thumbnail, (x, y))

        panels.append((location, image_name, panel))

        records.append({
            "location": location,
            "image": image_name,
            "label": label_name,
            "width": width,
            "height": height,
            "label_is_empty": True,
            "image_path": str(image_path),
        })

    csv_path = REPORT_DIR / "boreal_empty_label_review.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    rows = (len(panels) + COLUMNS - 1) // COLUMNS
    cell_width = THUMBNAIL_SIZE[0]
    cell_height = HEADER_HEIGHT + THUMBNAIL_SIZE[1]

    sheet = Image.new(
        "RGB",
        (
            COLUMNS * cell_width + (COLUMNS + 1) * GAP,
            rows * cell_height + (rows + 1) * GAP,
        ),
        "#dddddd",
    )

    draw = ImageDraw.Draw(sheet)

    for index, (location, image_name, panel) in enumerate(panels):
        row = index // COLUMNS
        col = index % COLUMNS

        x = GAP + col * (cell_width + GAP)
        y = GAP + row * (cell_height + GAP)

        draw.text(
            (x + 8, y + 8),
            f"{location} | {image_name}",
            fill="black",
        )

        sheet.paste(panel, (x, y + HEADER_HEIGHT))

    image_output = REPORT_DIR / "boreal_empty_label_contact_sheet.jpg"
    sheet.save(image_output, quality=92)

    print("BOREAL EMPTY-LABEL IMAGE REVIEW")
    print("--------------------------------")
    print(f"Images inspected: {len(records)}")

    for record in records:
        print(
            f"{record['location']}: {record['image']} "
            f"({record['width']}x{record['height']})"
        )

    print("\nOUTPUTS")
    print(f"Contact sheet: {image_output}")
    print(f"Image report: {csv_path}")
    print("\nInspection preparation: PASS")


if __name__ == "__main__":
    main()
