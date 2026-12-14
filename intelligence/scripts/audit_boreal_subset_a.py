
from pathlib import Path
from collections import Counter
import shutil
import zipfile

archive = (
    Path.home() / "Downloads" /
    "1dce1023-493a-4d63-a906-f2a44f831898_uq1hxkxq.zip"
)

base = "Boreal-Forest-Fire/Boreal-Forest-Fire-Subset-A/"
locations = ["Empty", "Evo", "Heinola", "Karkkila", "Ruokolahti"]

empty_by_location = Counter()
extra_empty_examples = []
class_counts = Counter()
total_boxes = 0
invalid_rows = 0
missing_images = []
labels_without_images = []

with zipfile.ZipFile(archive) as z:
    files = [x.filename for x in z.infolist() if not x.is_dir()]

    for location in locations:
        image_dir = base + location + "-Images/"
        label_dir = base + location + "-Labels/"

        images = {
            Path(x).stem for x in files
            if x.startswith(image_dir) and x.lower().endswith(".jpg")
        }
        labels = {
            Path(x).stem for x in files
            if x.startswith(label_dir) and x.endswith(".txt")
        }

        missing_images.extend(labels - images)
        labels_without_images.extend(images - labels)

    label_files = [
        x for x in files
        if "-Labels/" in x and x.endswith(".txt")
    ]

    for filename in label_files:
        content = z.read(filename).decode("utf-8", "replace").strip()

        if not content:
            location = filename.split("/")[-2].replace("-Labels", "")
            empty_by_location[location] += 1

            if location != "Empty":
                extra_empty_examples.append(filename)
            continue

        for line in content.splitlines():
            values = line.split()

            try:
                if len(values) != 5:
                    raise ValueError()

                class_id = int(values[0])
                x, y, width, height = map(float, values[1:])

                class_counts[class_id] += 1
                total_boxes += 1

                if (
                    not all(0 <= v <= 1 for v in
                            [x, y, width, height])
                    or width <= 0 or height <= 0
                ):
                    invalid_rows += 1

            except (ValueError, IndexError):
                invalid_rows += 1

disk = shutil.disk_usage(archive.anchor)

print("\nEMPTY LABELS BY LOCATION")
for location in locations:
    print(f"{location}: {empty_by_location[location]}")

print("\nEMPTY LABELS OUTSIDE EMPTY FOLDER:")
print("Count:", len(extra_empty_examples))
for name in extra_empty_examples[:10]:
    print(name)

print("\nANNOTATION SUMMARY")
print("Boxes:", total_boxes)
print("Class counts:", dict(class_counts))
print("Invalid rows:", invalid_rows)
print("Unmatched images:", len(labels_without_images))
print("Unmatched labels:", len(missing_images))

print("\nDISK SPACE")
print("C: drive free GB:", round(disk.free / 1e9, 2))
print("Archive uncompressed GB: approximately 13.07")
