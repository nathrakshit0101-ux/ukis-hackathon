
from pathlib import Path
import json
import platform
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DATA_YAML = (
    ROOT / "intelligence" / "data" / "processed" /
    "drone_datasets" / "uavs_ffdb" / "detection" /
    "uavs_ffdb_fire.yaml"
)

OUTPUT = ROOT / "intelligence" / "artifacts" / "uavs_ffdb_yolo"
OUTPUT.mkdir(parents=True, exist_ok=True)

if not DATA_YAML.exists():
    raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")

print("VANDRISHTI AI — UAV FIRE DETECTOR TRAINING")
print("Model: YOLO11n")
print("Device: CPU")
print("PyTorch:", torch.__version__)
print("CPU threads:", torch.get_num_threads())
print("Dataset:", DATA_YAML)
print("Output:", OUTPUT)

model = YOLO("yolo11n.pt")

results = model.train(
    data=str(DATA_YAML),
    epochs=20,
    imgsz=224,
    batch=2,
    device="cpu",
    workers=0,
    patience=5,
    cache=False,
    amp=False,
    pretrained=True,
    optimizer="AdamW",
    project=str(OUTPUT),
    name="uavs_ffdb_fire_yolo11n",
    exist_ok=True,
    plots=True,
    save=True,
    seed=42,
    deterministic=True,
    verbose=True
)

best_model = (
    OUTPUT / "uavs_ffdb_fire_yolo11n" / "weights" / "best.pt"
)

report = {
    "project": "VanDrishti AI",
    "task": "UAV fire object detection",
    "dataset": "UAVs-FFDB",
    "model": "YOLO11n",
    "training_device": "CPU",
    "epochs_requested": 20,
    "image_size": 224,
    "batch_size": 2,
    "best_model_exists": best_model.exists(),
    "best_model_path": str(best_model),
    "pytorch_version": torch.__version__,
    "python_version": platform.python_version(),
    "limitations": [
        "Dataset imagery originates from Adana, Turkey.",
        "This model is not locally validated for Uttarakhand.",
        "Sequence-based splits do not establish independent flight sessions.",
        "Training metrics do not establish field detection performance."
    ]
}

report_path = OUTPUT / "training_run_summary.json"
report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nTRAINING SCRIPT FINISHED")
print("Best model exists:", best_model.exists())
print("Summary:", report_path)
